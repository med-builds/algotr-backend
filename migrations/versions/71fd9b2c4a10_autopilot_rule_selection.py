"""Persist the rule selection shared by readiness, API and native node."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "71fd9b2c4a10"
down_revision = "d8f3a2c01e56"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Until the API publishes the current configuration, no rule may send new broker targets.
    op.add_column(
        "autopilot",
        sa.Column("rule_names", JSONB),
        schema="platform",
    )


def downgrade() -> None:
    op.drop_column("autopilot", "rule_names", schema="platform")
