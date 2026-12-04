"""create daily_sentiment table

Revision ID: 0003_daily_sentiment
Revises: 0002_continuous_aggregates
Create Date: 2026-12-02 19:20:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0003_daily_sentiment"
down_revision: Union[str, None] = "0002_continuous_aggregates"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "daily_sentiment",
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("finbert_score", sa.Numeric(), nullable=True),
        sa.Column("vader_score", sa.Numeric(), nullable=True),
        sa.Column("n_articles", sa.Integer(), nullable=False),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("symbol", "trade_date", name="pk_daily_sentiment"),
    )


def downgrade() -> None:
    op.drop_table("daily_sentiment")
