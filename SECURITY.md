# Running generated submissions

Use disposable workers without personal files, production credentials or access to other services. Run one submission per fresh environment. The standalone scoring command disables networking. Harbor Docker uses public networking. Configure worker isolation before using a model or other untrusted source.

The verifier receives the submitted production tree and executes code from it. Evaluation code and solutions are public. A submission can be tailored to visible test cases or interfere with its own test process. Review unexpected scores and validate research conclusions against independent cases. Discard infrastructure failures from training. Keep raw logs local and review them before sharing.

Report operational problems privately to the deployment operator with the task ID, release, relevant command and a minimal example. Remove account identifiers, environment data and private source from the report.

## SFT collection

The optional teacher command sends the instruction, requested source lines and
prior exchanges to the selected endpoint. Use a service authorized to process
the repository. Keep proposals and local adapters under `local-data/`. The
collector rejects common secret patterns, invalid read paths and malformed
requests. It cannot detect all sensitive information. Review the actual content
and rights before running or sharing a candidate. Verification applies a patch to
a temporary copy and executes submitted code inside the Docker scorer. Only
verify reviewed patches on isolated workers. Treat externally supplied scores
and record digests as untrusted until independently reproduced.
