# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise DSL nodes."""

from __future__ import annotations

from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any, ClassVar

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import Column, DataType
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr

if TYPE_CHECKING:
    from typing import Self

    from rmm.pylibrmm.stream import Stream

    from cudf_polars.containers import DataFrame

__all__ = ["BitwiseFunction"]

_UNSIGNED_TYPE: dict[plc.TypeId, plc.TypeId] = {
    plc.TypeId.INT8: plc.TypeId.UINT8,
    plc.TypeId.INT16: plc.TypeId.UINT16,
    plc.TypeId.INT32: plc.TypeId.UINT32,
    plc.TypeId.INT64: plc.TypeId.UINT64,
}


def _count_leading_zeros(
    column: plc.Column, out_type: plc.DataType, stream: Stream
) -> plc.Column:
    """Count leading zero bits for an integer column via IEEE-754 exponent extraction."""
    col_type = column.type()
    bit_width = 8 * plc.types.size_of(col_type)
    unsigned_id = _UNSIGNED_TYPE.get(col_type.id())
    u = (
        plc.unary.bit_cast(column, plc.DataType(unsigned_id))
        if unsigned_id is not None
        else column
    )
    if bit_width == 64:
        # Clear adjacent 1-bits (u & ~(u >> 1)) so converting to Float64 can
        # never round up to the next power of 2 near 2**k - 1.
        shifted = plc.binaryop.binary_operation(
            u,
            plc.Scalar.from_py(1, plc.DataType(plc.TypeId.INT32), stream=stream),
            plc.binaryop.BinaryOperator.SHIFT_RIGHT_UNSIGNED,
            u.type(),
            stream=stream,
        )
        u = plc.transform.compute_column(
            plc.Table([u, shifted]),
            plc.expressions.Operation(
                plc.expressions.ASTOperator.BITWISE_AND,
                plc.expressions.ColumnReference(0),
                plc.expressions.Operation(
                    plc.expressions.ASTOperator.BIT_INVERT,
                    plc.expressions.ColumnReference(1),
                ),
            ),
            stream=stream,
        )
        del shifted
    if bit_width <= 16:
        float_type = plc.DataType(plc.TypeId.FLOAT32)
        bits_type = plc.DataType(plc.TypeId.UINT32)
        shift, bias = 23, 127
    else:
        float_type = plc.DataType(plc.TypeId.FLOAT64)
        bits_type = plc.DataType(plc.TypeId.UINT64)
        shift, bias = 52, 1023
    u = plc.unary.bit_cast(plc.unary.cast(u, float_type, stream=stream), bits_type)
    u = plc.binaryop.binary_operation(
        u,
        plc.Scalar.from_py(shift, plc.DataType(plc.TypeId.INT32), stream=stream),
        plc.binaryop.BinaryOperator.SHIFT_RIGHT_UNSIGNED,
        out_type,
        stream=stream,
    )
    u = plc.binaryop.binary_operation(
        plc.Scalar.from_py(bias + bit_width - 1, out_type, stream=stream),
        u,
        plc.binaryop.BinaryOperator.SUB,
        out_type,
        stream=stream,
    )
    return plc.replace.clamp(
        u,
        plc.Scalar.from_py(None, out_type, stream=stream),
        plc.Scalar.from_py(bit_width, out_type, stream=stream),
        stream=stream,
    )


class BitwiseFunction(Expr):
    """Bitwise counting functions on integer and Boolean columns."""

    class Name(IntEnum):
        """Internal and picklable representation of polars' `BitwiseFunction`."""

        CountOnes = auto()
        CountZeros = auto()
        LeadingOnes = auto()
        LeadingZeros = auto()
        TrailingOnes = auto()
        TrailingZeros = auto()

        @classmethod
        def from_polars(cls, obj: Any) -> Self:
            """Convert from polars' `BitwiseFunction`."""
            _, name = str(obj).split(".", maxsplit=1)
            try:
                return cls[name]
            except KeyError:
                raise NotImplementedError(f"{obj} is not supported") from None

    __slots__ = ("name", "options")
    _non_child = ("dtype", "name", "options")

    _valid_ops: ClassVar[frozenset[Name]] = frozenset(
        {Name.CountOnes, Name.CountZeros, Name.LeadingOnes, Name.LeadingZeros}
    )

    def __init__(
        self,
        dtype: DataType,
        name: BitwiseFunction.Name,
        options: tuple[Any, ...],
        *children: Expr,
    ) -> None:
        self.dtype = dtype
        self.options = options
        self.name = name
        self.children = children
        self.is_pointwise = True
        if self.name not in self._valid_ops:
            raise NotImplementedError(
                f"BitwiseFunction.{self.name.name} is not supported"
            )
        (child,) = children
        input_type = child.dtype.polars_type
        if not (input_type.is_integer() or isinstance(input_type, pl.Boolean)):
            raise NotImplementedError(
                f"BitwiseFunction.{self.name.name} is not supported "
                f"for {input_type} input"
            )

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        (child,) = self.children
        column = child.evaluate(df, context=context)
        out_type = self.dtype.plc_type
        if isinstance(child.dtype.polars_type, pl.Boolean):
            if self.name in {self.Name.CountOnes, self.Name.LeadingOnes}:
                result = plc.unary.cast(column.obj, out_type, stream=df.stream)
            else:
                result = plc.binaryop.binary_operation(
                    plc.Scalar.from_py(1, out_type, stream=df.stream),
                    column.obj,
                    plc.binaryop.BinaryOperator.SUB,
                    out_type,
                    stream=df.stream,
                )
            return Column(result, dtype=self.dtype)
        if self.name in {self.Name.LeadingOnes, self.Name.LeadingZeros}:
            bits = (
                plc.unary.unary_operation(
                    column.obj, plc.unary.UnaryOperator.BIT_INVERT, stream=df.stream
                )
                if self.name == self.Name.LeadingOnes
                else column.obj
            )
            return Column(
                _count_leading_zeros(bits, out_type, df.stream), dtype=self.dtype
            )
        result = plc.unary.unary_operation(
            column.obj, plc.unary.UnaryOperator.BIT_COUNT, stream=df.stream
        )
        if self.name == self.Name.CountZeros:
            bit_width = 8 * plc.types.size_of(child.dtype.plc_type)
            result = plc.binaryop.binary_operation(
                plc.Scalar.from_py(bit_width, out_type, stream=df.stream),
                result,
                plc.binaryop.BinaryOperator.SUB,
                out_type,
                stream=df.stream,
            )
            return Column(result, dtype=self.dtype)
        return Column(result, dtype=DataType(pl.Int32())).astype(self.dtype, df.stream)
