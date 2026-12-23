# From a deferred prediction to a checked heat-transfer result

A homogeneous strip 1 m long, 0.2 m wide is insulated at the top and bottom.
The left edge is at 300 K. A deliberately narrow predictor knows only one
right-edge temperature: 350 K. What should happen at 450 K?

Use a disposable copy of this directory and an installed AgentFEM with a
working serial heat solver. The launched project uses isolated Python, not
your source checkout or PYTHONPATH. No training package or weights are needed.

To run just the finite-element reference from this directory, use
`agentfem run --local-runtime`. It defaults to the same 450 K as the review
client. The result includes five probe temperatures and the full
`temperature.xdmf` field. This direct solve does not exercise the review ledger.

```sh
python review.py plan ../trial --hot 350
python review.py plan ../trial
python review.py submit ../trial
python review.py recover ../trial
python review.py fetch ../trial
python review.py inspect ../trial
```

1. The first request is answered directly. The second prints a plan,
   **without** allocating a solve. Neither command writes the workspace.
2. Only `submit` authorizes a run. The example creates one workspace per
   request. It writes a summary before dispatch, reserves its only call,
   and sends just the configuration, case and shared problem definition to
   a separate local job folder. `review.py` stays on the client.
3. `recover` reopens the original plan and ledger. It cannot submit a new
   job. The same run ID and zero remaining calls are expected even after
   restarting Python. Preserve the workspace, arguments and project files.
4. `fetch` checks and imports that run into `outputs/<run_id>/` without
   changing the current project result. The target project recomputes
   the field request identity from the actual temperature and layout.
5. `inspect` works offline. It verifies the publication and the solver's
   claim, then compares five probe temperatures with 315, 345, 375, 405,
   435 K, respectively, within 1e-7 K. This checks the reference run,
   not predictive accuracy at 450 K. A different temperature requires the
   same `--hot` argument on **every** command and a fresh approved workspace.

## Apply this to another model

Initialize once with `book = learning.FieldReviews.create(path, calls=n)`
per authorized local controller. Retain `book.ledger_id` separately. After
a restart reopen `learning.FieldReviews(path, calls=n, expected_ledger=saved_id)`.
The constructor never creates or repairs a database. Keep the prior
inspection-only ledger if upgrading from an experimental build without a
controller ID. Do not issue a second allowance to recover a lost reply.
Use `plan` on a deferred decision, archive `job.summary()` and
later call `restore` with the same explicitly declared assets and arguments.
The summary contains identifiers, not your input values. Protect the ledger,
project and outputs as sensitive local data. Do not put secrets in arguments.
The project is trusted Python, not a sandbox or an untrusted upload service.

Use `submit(job, target=..., authorize=True)` only when a new run is permitted.
Use the default `authorize=False` after a lost reply. A reserved but unconfirmed
submission stays charged; reconcile it manually. Do not change the policy ID,
delete the database or substitute a new ledger to retry. The limit counts
reservations, not CPU time, and is not a distributed quota.

`book.summary()` reads the local ledger even when the worker and project are
offline. A job is `reserved` (possibly never started), `receipt` (an exact run
ID is known) or `published` (checked files have been fetched). Nothing in
this snapshot reports a completed or scientifically accepted solve. If the
decision has since been repeated, pass the **current** deferred decision
to `book.inspect(job, decision=current, check=check)`; old policy, model
or request identities are rejected. Omitting it inspects the archived job
only. Confirm the project release is still current before acting on it.

A matching logical ID, a completed run and scientific acceptance are distinct.
Pass a project-owned `check(record, folder)` to `inspect`. Check units,
coordinates and the application-specific tolerance, not just array shapes.
The check must not change inputs or results. Treat any other status, including
`unchecked`, as no answer. Local consistency checks do not authenticate the
producer or establish experimental validity.

The ledger acquires a [SQLite write transaction](https://www.sqlite.org/lang_transaction.html)
before counting and reserving, never during the solve. Keep it on a local
disk. Reopening uses [SQLite read-only or read-write modes](https://www.sqlite.org/uri.html),
never create-on-open. The ID and integrity checks cannot detect restoring
the whole ledger to a prior version with the same ID. The retry design
follows the distinction between identity and intent
in [Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/).

## Transport validation

From the repository root on POSIX, with the current wheel installed, run:

```sh
python -I validation/portability/check_field_review.py /path/to/new-local-folder
```

This gate starts an independent local worker. It drops the reply after
commit and again after requesting the published result, reconnects and
verifies the probes. It is not an SSH, WSL or second-host test. A separate
validation option accepts an explicitly configured, trusted SSH destination;
see `--help`. The transport adapter is experimental. Never enable transfers
without authorization.
