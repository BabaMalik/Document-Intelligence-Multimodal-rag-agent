import pandas as pd


class TableSerializer:
    """Converts pandas DataFrames to text representations for embedding."""

    def to_markdown(self, df: pd.DataFrame, caption: str = "") -> str:
        """Convert DataFrame to markdown table with optional caption."""
        header = f"## Table: {caption}\n\n" if caption else ""
        return header + df.to_markdown(index=False)

    def to_natural_language(self, df: pd.DataFrame, caption: str = "") -> str:
        """Convert DataFrame to natural language sentences for embedding.

        Each row becomes a descriptive sentence, making table content
        searchable by semantic meaning.
        """
        lines = []
        if caption:
            lines.append(f"Table: {caption}")

        columns = list(df.columns)
        for row_idx, row in df.iterrows():
            parts = [f"{col} is {row[col]}" for col in columns if str(row[col]).strip()]
            if parts:
                lines.append(f"Row {row_idx + 1}: {', '.join(parts)}.")

        return "\n".join(lines)

    def to_metadata(self, df: pd.DataFrame) -> dict:
        """Extract metadata about the table structure."""
        return {
            "columns": list(df.columns),
            "row_count": len(df),
            "col_count": len(df.columns),
            "sample_values": {
                col: str(df[col].iloc[0]) if len(df) > 0 else ""
                for col in df.columns[:5]  # First 5 columns only
            },
        }
