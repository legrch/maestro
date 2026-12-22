"""The size guards that remain after the owner decision of 2026-12-05: reviewers return
whatever they want, and nothing here limits what a review may say or what a reviewer may read.

Every value below is a memory guard set far above any realistic size (a real R4 ladder is
33-53 KiB of reviews), never a verdict on a review. Exceeding one fails explicitly; nothing is
truncated into coverage. The same numbers appear in the JavaScript drivers and in
scripts/agent_transport/process.py, and tests/no-output-caps-test.py pins that they agree.
"""
MIB = 1024 * 1024

# One prompt, review document or journal record. Paging a larger message into chunks is fine
# (control_response.py), but one in-process string is bounded here, once, for every consumer.
NATIVE_RECORD_BYTES = 16 * MIB

# One child process's stdout and stderr together. A codex `exec --json` reviewer prints every
# tool-command output as a stdout event, so a reviewer that reads a lot must never trip this.
PROCESS_OUTPUT_BYTES = 256 * MIB
