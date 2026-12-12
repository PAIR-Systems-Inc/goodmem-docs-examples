# GoodMem and Mem0 local API checks

[probe.py](probe.py) runs one synthetic scenario against a fresh GoodMem
server and the Mem0 OSS Python library. [results.json](results.json) records
the checks on 2026-12-12. This fixture tests API behavior. Three short text
records cannot establish relative retrieval quality, cost or speed.

## Reproduce

Use Docker with Compose v2 and a POSIX shell. Tested on Linux x86-64 with
Compose 2.39.1.

```sh
./run.sh > actual.json
diff -u results.json actual.json
```

The first build downloads images and Python wheels. The test uses an internal
Docker network with no published ports. It needs no API keys or accounts.
Each invocation starts a new Compose project and removes its containers and
volumes on exit. A failed check exits nonzero. Build messages and warnings go
to stderr. An empty diff means the checked observations matched.

[compose.yaml](compose.yaml) pins the GoodMem v1.0.347 server and PostgreSQL 18
images by digest. [requirements.lock](requirements.lock) pins Python packages
and hashes, including mem0ai 2.2.1 and qdrant-client 1.19.1. Mem0 uses
embedded Qdrant and SQLite.

## Scenario

Alice and Bob have different planning rooms for the same project. Alice also
has an unrelated supply-closet note.

1. Store each note and a source label. Read back the exact text and label.
2. Ask the same question in each scope. Verify the expected first result and
   check every returned ID against that scope.
3. Change Alice’s room. Mem0 uses `update` on the existing ID. The GoodMem
   adapter indexes a replacement and then deletes the original. These two
   writes can briefly leave both versions visible. Check the corrected text,
   source label and top search hit.
4. Delete the corrected record. Verify its absence by ID and in search. Check
   that Alice’s other note and Bob’s original note remain searchable. This
   checks the active APIs only. It says nothing about history or backups.

## Scope and access

GoodMem uses one memory space per person. A separate user enrolls with
`SPACE_VIEWER` on Alice’s space. A second check uses a scoped API key with a
ceiling covering only `LIST_MEMORY` and `READ_MEMORY` there. For each
credential the probe verifies retrieval, a successful content read, a denied
read in Bob’s space and a denied delete in Alice’s. It also repeats the
viewer’s read after revoking the role.

Mem0 runs in the application process. The probe passes `user_id` on writes and
a matching filter on searches. It also checks that an unscoped search raises
`ValueError` and that the trusted application can call `get(id)` directly.
This tests a library’s filter contract. It makes no claim about authorization
on Mem0’s separate server, hosted platform or enterprise offerings.

## Controls and limits

[embeddings.py](embeddings.py) serves the same deterministic 384-dimensional
hashed word counts to both clients. It has no learned semantics. Mem0 uses
`infer=False` to store supplied text directly, so its LLM extraction and
automatic reconciliation are outside this test. The base Mem0 package emits
warnings about optional spaCy and fastembed dependencies. The fixture leaves
those features disabled. Neither environment exercises cloud services, paid
plans, document parsing or fine-tuning.
