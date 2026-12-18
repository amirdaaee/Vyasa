class VyasaError(Exception):
    """Base class for all Vyasa errors."""


class ConfigError(VyasaError):
    """Invalid or incomplete configuration, including missing secrets."""


class GitLabError(VyasaError):
    """GitLab API failure."""


class GitError(VyasaError):
    """Git clone/fetch/diff failure."""


class LLMError(VyasaError):
    """LLM request failure."""


class OpenVikingError(VyasaError):
    """OpenViking API failure."""


class DigestError(VyasaError):
    """Digest construction failure."""
