"""Erreurs métier traduites en réponses HTTP normalisées par l'API."""


class ServiceError(Exception):
    status, code = 400, "requete_invalide"

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message, self.details = message, details


class NotFound(ServiceError):
    status, code = 404, "introuvable"


class Conflict(ServiceError):
    status, code = 409, "conflit"


class Forbidden(ServiceError):
    status, code = 403, "acces_refuse"


class Unauthorized(ServiceError):
    status, code = 401, "non_authentifie"


class Unavailable(ServiceError):
    status, code = 503, "service_indisponible"


class TooManyRequests(ServiceError):
    status, code = 429, "trop_de_requetes"
