"""Run only on an empty, disposable Compose network. No external credentials."""

import json
import time
from importlib.metadata import version

import requests
from mem0 import Memory

import embeddings

# One conflicting answer per scope, plus a distractor for retrieval.
ALPHA = "Project Cedar uses the Juniper room for planning."
BETA = "Project Cedar uses the Birch room for planning."
DISTRACTOR = "The supply closet closes at six."
CORRECTED = "Project Cedar uses the Maple room for planning."
QUERY = "Project Cedar planning room"
RECORDS = {
    "alpha": ("alice", ALPHA),
    "beta": ("bob", BETA),
    "supply": ("alice", DISTRACTOR),
}


def check(actual, expected):
    if actual != expected:
        raise AssertionError(f"Expected {expected!r}, got {actual!r}")
    return actual


class GoodMem:
    """Fresh self-hosted server, one space per scope."""

    def __init__(self):
        for _ in range(120):
            try:
                info = self.call("GET", "system/info").json()
                break
            except (requests.ConnectionError, requests.Timeout):
                time.sleep(1)
        else:
            raise TimeoutError("GoodMem did not start")
        self.version = info["version"]
        self.key = self.call("POST", "system/init", {}).json()["rootApiKey"]
        model = self.post(
            "embedders",
            {
                "displayName": "Local fixture",
                "providerType": "OPENAI",
                "endpointUrl": embeddings.BASE,
                "modelIdentifier": embeddings.MODEL,
                "dimensionality": embeddings.DIM,
                "distributionType": "DENSE",
                "credentials": {
                    "kind": "CREDENTIAL_KIND_API_KEY",
                    "apiKey": {"inlineSecret": "unused"},
                },
            },
        )
        self.spaces = {
            scope: self.post(
                "spaces",
                {
                    "name": scope,
                    "spaceEmbedders": [
                        {"embedderId": model["embedderId"], "defaultRetrievalWeight": 1.0}
                    ],
                    "defaultChunkingConfig": {
                        "recursive": {
                            "chunkSize": 512,
                            "chunkOverlap": 0,
                            "keepStrategy": "KEEP_END",
                            "lengthMeasurement": "CHARACTER_COUNT",
                        }
                    },
                },
            )["spaceId"]
            for scope in ("alice", "bob")
        }

    @staticmethod
    def call(method, path, body=None, key=None, expected=None):
        headers = {"x-api-key": key} if key else {}
        if path == "memories:retrieve":
            headers["Accept"] = "application/x-ndjson"
        reply = requests.request(
            method, "http://goodmem:8080/v1/" + path, json=body, headers=headers, timeout=30
        )
        if expected is not None:
            check(reply.status_code, expected)
        elif not reply.ok:
            raise RuntimeError(f"{method} {path} {reply.status_code}: {reply.text[:500]}")
        return reply

    def post(self, path, data):
        return self.call("POST", path, data, self.key).json()

    def add(self, scope, text, label):
        data = self.post(
            "memories",
            {
                "spaceId": self.spaces[scope],
                "contentType": "text/plain",
                "originalContent": text,
                "metadata": {"source": label},
            },
        )
        return data["memoryId"]

    def read(self, item):
        for _ in range(120):
            rec = self.call("GET", f"memories/{item}", key=self.key).json()
            if rec["processingStatus"] == "COMPLETED":
                break
            if rec["processingStatus"] == "FAILED":
                raise RuntimeError(rec["processingHistory"])
            time.sleep(0.5)
        else:
            raise TimeoutError("Memory was not indexed")
        text = self.call("GET", f"memories/{item}/content", key=self.key).content.decode()
        return text, rec["metadata"]["source"]

    def search(self, scope, key=None, *, query=QUERY):
        resp = self.call(
            "POST",
            "memories:retrieve",
            {
                "message": query,
                "spaceKeys": [{"spaceId": self.spaces[scope]}],
                "requestedSize": 5,
            },
            key or self.key,
        )
        events = [json.loads(line) for line in resp.iter_lines() if line.strip()]
        return [
            e["retrievedItem"]["chunk"]["chunk"]["memoryId"]
            for e in events
            if e.get("retrievedItem")
        ]

    def delete(self, item):
        self.call("DELETE", f"memories/{item}", key=self.key)
        self.call("GET", f"memories/{item}", key=self.key, expected=404)

    def correct(self, item):
        # Index the replacement before retiring the old ID. Not an atomic change.
        replacement = self.add("alice", CORRECTED, "alpha-v2")
        check(self.read(replacement), (CORRECTED, "alpha-v2"))
        self.delete(item)
        return replacement

    def boundary(self, ids):
        user = self.post("users", {"email": "reader@example.invalid"})["userId"]
        assignment = self.post(
            "access-policy/role-assignments",
            {
                "principalId": user,
                "role": "SPACE_VIEWER",
                "assignedResource": {"kind": "SPACE", "resourceId": self.spaces["alice"]},
            },
        )
        enroll = self.post(f"users/{user}/enrollments", {})
        key = self.call(
            "POST",
            "user-enrollments:complete",
            {
                "enrollmentToken": enroll["enrollmentToken"],
            },
        ).json()["rawApiKey"]
        viewer_results = self.reader_checks(key, ids)
        self.call(
            "DELETE",
            "access-policy/role-assignments/" + assignment["roleAssignmentId"],
            key=self.key,
        )
        revoked = self.call("GET", f"memories/{ids['alpha']}/content", key=key, expected=403)

        # Independently limit an otherwise privileged identity to Alice's space.
        resource = {"kind": "SPACE", "resourceId": self.spaces["alice"]}
        limited = self.post(
            "apikeys",
            {
                "authorityMode": "SCOPED",
                "ceiling": [
                    {"operation": "LIST_MEMORY", "selector": "EXACT", "assignedResource": resource},
                    {
                        "operation": "READ_MEMORY",
                        "selector": "DIRECT_MEMBERS_OF",
                        "assignedResource": resource,
                    },
                ],
            },
        )
        return {
            "enrolled_space_viewer": viewer_results,
            "viewer_read_alice_after_role_revocation": revoked.status_code,
            "scoped_key": self.reader_checks(limited["rawApiKey"], ids),
        }

    def reader_checks(self, key, ids):
        own, other = ids["alpha"], ids["beta"]
        check(self.search("alice", key)[0], own)
        read = self.call("GET", f"memories/{own}/content", key=key, expected=200)
        check(read.content.decode(), ALPHA)
        denied = self.call("GET", f"memories/{other}/content", key=key, expected=403)
        delete = self.call("DELETE", f"memories/{own}", key=key, expected=403)
        return {
            "alice_top_hit": "alpha",
            "read_alice": read.status_code,
            "read_bob": denied.status_code,
            "delete_alice": delete.status_code,
        }


class Mem0:
    """In-process library, one user_id filter per scope. No LLM extraction."""

    def __init__(self):
        self.version = version("mem0ai")
        self.memory = Memory.from_config(
            {
                "embedder": {
                    "provider": "openai",
                    "config": {
                        "model": embeddings.MODEL,
                        "embedding_dims": embeddings.DIM,
                        "openai_base_url": embeddings.BASE,
                    },
                },
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "embedding_model_dims": embeddings.DIM,
                        "path": "/tmp/fixture",
                    },
                },
                "history_db_path": "/tmp/history.sqlite",
            }
        )

    def add(self, scope, text, label):
        reply = self.memory.add(text, user_id=scope, metadata={"source": label}, infer=False)
        return reply["results"][0]["id"]

    def read(self, item):
        rec = self.memory.get(item)
        return rec["memory"], rec["metadata"]["source"]

    def search(self, scope, *, query=QUERY):
        result = self.memory.search(query, filters={"user_id": scope}, top_k=5)
        return [row["id"] for row in result["results"]]

    def delete(self, item):
        self.memory.delete(item)
        check(self.memory.get(item), None)

    def correct(self, item):
        self.memory.update(item, text=CORRECTED, metadata={"source": "alpha-v2"})
        return item

    def boundary(self, ids):
        try:
            self.memory.search(QUERY)
        except ValueError as exc:
            if "user_id" not in str(exc):
                raise
        else:
            raise AssertionError("An unscoped query did not raise ValueError")
        check(self.memory.get(ids["beta"])["memory"], BETA)
        return {"search_without_filter": "ValueError", "trusted_caller_get_by_id": "beta"}


def scenario(client):
    ids = {label: client.add(scope, text, label) for label, (scope, text) in RECORDS.items()}
    for label, (_, text) in RECORDS.items():
        check(client.read(ids[label]), (text, label))
    report = {"version": client.version, "source_text_and_metadata_verified": sorted(ids)}
    for scope, target in [("alice", "alpha"), ("bob", "beta")]:
        hits = client.search(scope)
        check(hits[0], ids[target])
        allowed = {ids[label] for label, (owner, _) in RECORDS.items() if owner == scope}
        check(set(hits) - allowed, set())
        report[scope + "_top_hit"] = target
    report["boundary"] = client.boundary(ids)
    changed = client.correct(ids["alpha"])
    check(client.read(changed), (CORRECTED, "alpha-v2"))
    check(client.search("alice")[0], changed)
    if changed != ids["alpha"]:
        check(ids["alpha"] in client.search("alice"), False)
    report["correction"] = {"same_id": changed == ids["alpha"], "new_top_hit": "alpha-v2"}
    client.delete(changed)
    check(changed in client.search("alice"), False)
    check(client.search("alice", query="supply closet")[0], ids["supply"])
    check(client.search("bob")[0], ids["beta"])
    report["after_delete"] = {
        "corrected_record_absent_by_id_and_search": True,
        "alice_supply_query_top_hit": "supply",
        "bob_top_hit": "beta",
    }
    return report


if __name__ == "__main__":
    embeddings.serve()
    results = {}
    for name, api in [("mem0_oss", Mem0), ("goodmem", GoodMem)]:
        results[name] = scenario(api())
    print(json.dumps(results, indent=2, sort_keys=True))
