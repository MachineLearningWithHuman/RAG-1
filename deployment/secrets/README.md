Local Docker Compose secrets (git-ignored, never commit them). Each is
mounted at /run/secrets/<name> and read through the *_FILE variables
(app/core/secrets.py):

- postgres_password.txt     PostgreSQL password of `raguser` (must match the
                            password the data volume was initialised with)
- jwt_secret_key.txt        JWT signing key for the containerised API
- metrics_bearer_token.txt  Bearer token Prometheus uses to scrape /metrics

Generate the random ones without a trailing newline:

    python -c "import secrets; print(secrets.token_urlsafe(64), end='')" > jwt_secret_key.txt
    python -c "import secrets; print(secrets.token_urlsafe(48), end='')" > metrics_bearer_token.txt

Staging and production use a secrets manager instead.
