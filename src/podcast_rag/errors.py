class PodcastRagError(Exception):
    pass


class InputFormatError(PodcastRagError):
    pass


class NetworkError(PodcastRagError):
    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class GroundingError(PodcastRagError):
    pass


class GenerationError(PodcastRagError):
    pass


class ContextBudgetError(PodcastRagError):
    pass


class MapReduceBudgetError(PodcastRagError):
    pass
