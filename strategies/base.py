"""Base class for all event-driven MES strategies."""

from engine.types import Bar, Order, Fill, AccountState


class EventStrategy:
    """Abstract base for event-driven strategies.

    Subclasses must implement on_bar() at minimum.
    Metadata fields are used by the registry and CLI for display.
    """

    # Metadata — override in subclasses
    strategy_id: str = ""
    name: str = ""
    category: str = ""
    hypothesis: str = ""
    source_papers: str = ""

    def on_bar(self, bar: Bar, account: AccountState) -> list[Order]:
        """Process a single bar. Return orders to submit."""
        return []

    def on_fill(self, fill: Fill) -> None:
        """Called when an order fills."""
        pass

    def on_day_start(self, date) -> None:
        """Called at the start of each trading day."""
        pass

    def on_day_end(self, date) -> None:
        """Called at end of each trading day."""
        pass

    def get_parameters(self) -> dict:
        """Return current parameter values for logging."""
        return {}
