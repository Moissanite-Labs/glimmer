"""Read-only launch checks. No repository creation or job submission."""
from datetime import datetime, timezone

REPO = "meta-models/Muse-Glimmer-1.5-30B"
REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
TARGET = "ahrazzle/SiliGlimmer-1.5-Dyadic-Cathedral-staging"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def preflight(api):
    user = api.whoami()
    require(user["name"] == TARGET.split("/")[0], "wrong staging account")
    expires = user["auth"].get("expiresAt")
    if expires:
        ttl = datetime.fromisoformat(expires.replace("Z", "+00:00")) - datetime.now(timezone.utc)
        require(ttl.total_seconds() > 5400, "credential expires too soon")
    api.auth_check(REPO)
    require(api.model_info(REPO, revision=REV).sha == REV, "missing upstream revision")
    auth = user["auth"]
    require(auth.get("accessToken", {}).get("role") != "read", "read-only credential")
    require(not api.repo_exists(TARGET), "staging name already taken")


if __name__ == "__main__":
    from huggingface_hub import HfApi
    preflight(HfApi(token=True))
    print(f"Upstream accessible, private staging name available: {TARGET}")
