"""Owner-selected OpenCode trial lanes; no credential or account mutation."""
import os
import re
from datetime import date
from pathlib import Path

# Owner decision 2026-11-17: an Eco worker chain spreads over many Go models,
# each with its own allowance, so a queue, native reserve included, may hold
# up to 20 entries.
MAX_QUEUE_ENTRIES = 20
# These exact identities were admitted by the legacy receipt format before
# Go execution declarations. They keep already prepared receipts readable.
HISTORICAL_GO_MODELS = {
    'minimax-go': 'minimax-m3.1-flash',
    'glm-flash-go': 'glm-5.3-flash',
    'glm-go': 'glm-5.3',
    'kimi-go': 'kimi-k3',
    'kimi-pro-go': 'kimi-k3.1-pro',
    'deepseek-flash-go': 'deepseek-v4.1-flash',
    'qwen-flash-go': 'qwen3.8-flash',
    'deepseek-pro-go': 'deepseek-v4-pro',
}
GO_ALIASES = frozenset(HISTORICAL_GO_MODELS)


# Owner-admitted Zen free families (bench 2026-11-17). Only free endpoints in
# the Zen namespace qualify; LongCat Zen and any "contributor" endpoint (the Go
# Iceman Contributor) stay excluded. Concrete IDs live in the registry.
ZEN_FREE_FAMILIES = ('beam', 'inkling', 'flint', 'nemotron', 'iceman')
# Families whose terms use requests for training or model improvement. The
# owner allows them for every repository except Vault (data policy
# 2026-11-17). The registry must flag each of them (`"training": true`); it may
# flag more identities, never fewer.
TRAINING_FAMILIES = ('inkling', 'flint', 'nemotron', 'iceman')


def _zen_family(model_id, families):
    if not isinstance(model_id, str) or not model_id.lower().startswith('opencode/'):
        return False
    name = model_id.lower().rsplit('/', 1)[-1]
    return re.match(r'^(%s)-' % '|'.join(families), name) is not None and 'contributor' not in name


def training_family(model_id):
    """A Zen endpoint of a training family; such identities must be flagged."""
    return _zen_family(model_id, TRAINING_FAMILIES)


VAULT_TRAINING_EXCLUSION = 'vault-training-excluded'


def vault_root():
    """The owner's Vault, resolved through symlinks; HOME is read per call."""
    return Path(os.path.realpath(Path.home() / 'vault'))


class _Undetermined(Exception):
    """Repository identity could not be established; callers fail closed."""


GIT_SECONDS = 10


def _git(directory, *args, quiet_missing=False):
    """One bounded read-only Git query; None means "not a Git repository".

    With quiet_missing, a silent exit 1 (`rev-parse --verify -q` of an absent
    name) returns an empty answer instead of an undetermined identity.
    """
    import subprocess
    env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
    env['GIT_OPTIONAL_LOCKS'] = '0'
    try:
        done = subprocess.run(['git', '-C', os.fspath(directory), *args], env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=GIT_SECONDS)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise _Undetermined() from None
    if done.returncode != 0:
        if quiet_missing and done.returncode == 1 and not done.stderr.strip() and not done.stdout.strip():
            return ''
        if b'not a git repository' in done.stderr.lower():
            return None
        raise _Undetermined()
    try:
        return done.stdout.decode('utf-8', 'strict')
    except UnicodeError:
        raise _Undetermined() from None


def _same_file(left, right):
    try:
        return os.path.samefile(left, right)
    except (OSError, ValueError):
        return False


def _within(path, root):
    """Filesystem identity along the ancestors, plus a case-folded comparison.

    samefile compares device and inode, so a differently cased spelling on a
    case-insensitive volume still matches. The case-folded form only widens
    the match (fail closed on a case-sensitive volume).
    """
    if any(_same_file(candidate, root) for candidate in (path, *path.parents)):
        return True
    folded, base = str(path).casefold(), str(root).casefold()
    return folded == base or folded.startswith(base.rstrip(os.sep) + os.sep)


def _repository(directory):
    """(common Git dir, root commits) of a checkout, or None outside Git.

    Git reports a worktree whose `.git` file names a missing or broken gitdir
    as "not a git repository"; any `.git` entry at or above the directory
    makes that answer undetermined instead of "plain directory".
    """
    raw = _git(directory, 'rev-parse', '--path-format=absolute', '--git-common-dir', '--is-shallow-repository')
    if raw is None:
        base = Path(directory)
        if any(os.path.lexists(candidate / '.git') for candidate in (base, *base.parents)):
            raise _Undetermined()
        return None
    lines = raw.splitlines()
    if len(lines) != 2 or lines[1] not in ('true', 'false'):
        raise _Undetermined()
    if lines[1] == 'true':
        raise _Undetermined()  # A shallow history hides its real root commits.
    head = _git(directory, 'rev-parse', '--verify', '-q', 'HEAD^{commit}', quiet_missing=True)
    roots = frozenset()
    if head is not None and head.strip():
        listed = _git(directory, 'rev-list', '--max-parents=0', 'HEAD')
        if listed is None:
            raise _Undetermined()
        roots = frozenset(line for line in listed.split() if re.fullmatch(r'[0-9a-f]{40}([0-9a-f]{24})?', line))
        if not roots:
            raise _Undetermined()
    return Path(lines[0]), roots


VAULT_IDENTITY_UNDETERMINED = 'vault-identity-undetermined'


def vault_status(path):
    """'vault', 'undetermined' or None for one workspace.

    Vault by location: the path resolves to ~/vault or below it, or ~/vault is
    inside it (a home or ancestor directory). Both use filesystem identity, so
    a case variant on a case-insensitive volume matches. Vault by repository:
    the workspace's Git common directory is Vault's (a worktree elsewhere), or
    its root commits include Vault's (a clone elsewhere). Anything that cannot
    be determined (a shallow clone, a missing directory, a broken `.git`, a
    Git failure) is 'undetermined', which excludes training models too.
    """
    try:
        resolved = Path(os.path.realpath(os.fspath(path)))
        root = vault_root()
        lexical = Path(os.path.abspath(Path.home() / 'vault'))
        if _within(resolved, root):
            return 'vault'
        # A directory holding an existing Vault (home, an ancestor) is Vault.
        if os.path.lexists(lexical) and (_within(root, resolved) or _within(lexical, resolved)):
            return 'vault'
        if not root.is_dir():
            return None  # No Vault on this machine: nothing to match.
        vault = _repository(root)
        if vault is None:
            return None  # Vault is not a Git repository: location is its only identity.
        if not resolved.is_dir():
            raise _Undetermined()
        target = _repository(resolved)
        if target is None:
            return None
        return 'vault' if _same_file(target[0], vault[0]) or bool(target[1] & vault[1]) else None
    except (_Undetermined, TypeError, ValueError, OSError):
        return 'undetermined'


def inside_vault(path):
    """True when a workspace is Vault or its Vault identity is undetermined."""
    return vault_status(path) is not None


def _workspaces(workspace):
    if isinstance(workspace, (list, tuple, set, frozenset)):
        return tuple(workspace)
    return (workspace,)


def training_models(models=None):
    """Registry-flagged concrete training IDs; training families count regardless."""
    ids = set()
    for identity in (models or {}).values():
        if type(identity) is dict and identity.get('training') is True and type(identity.get('id')) is str:
            ids.add(identity['id'].lower())
    return frozenset(ids)


def training_excluded(model_id, workspace, training=None):
    """Reason to drop a training model for this workspace, or None.

    Applies to worker and review dispatch alike; only Vault workspaces exclude.
    `workspace` is one path or a sequence (every review target counts). An
    unknown or empty workspace excludes, so a caller that cannot name its
    workspace never sends Vault content to a training endpoint. Repository
    identity is only inspected for a training model.
    """
    if not isinstance(model_id, str) or not (training_family(model_id) or model_id.lower() in (training or ())):
        return None
    paths = _workspaces(workspace)
    if not paths:
        return VAULT_IDENTITY_UNDETERMINED
    states = {None if path is None else vault_status(path) for path in paths} | (
        {'undetermined'} if any(path is None for path in paths) else set())
    if 'vault' in states:
        return VAULT_TRAINING_EXCLUSION
    return VAULT_IDENTITY_UNDETERMINED if 'undetermined' in states else None


def model_allowed(model_id):
    """Concrete IDs, including redirected aliases, must respect the owner's exclusions."""
    if not isinstance(model_id, str):
        return False
    value = model_id.lower()
    if value == 'opencode-go/mimo-v2.6-flash':
        return False
    if value.startswith(('zai-coding-plan/', 'api.deepseek.com/')):
        return False
    name = value.rsplit('/', 1)[-1]
    # Exclusions first: an admitted family name never carries a LongCat or
    # contributor endpoint (or another retained exclusion) past this point.
    if (re.search(r'(^|[-_.])contributor([-_.]|$)', name)
            or (re.search(r'(^|[-_.])longcat([-_.]|$)', name) and not re.match(r'^opencode-go/longcat([-_.]|$)', value))
            or (name.startswith('mimo-') and name.endswith('-free')) or re.match(r'^qwen3\.8-max(?:$|[-_.])', name)):
        return False
    if _zen_family(value, ZEN_FREE_FAMILIES) and value.endswith('-free'):
        return True
    # The owner selected these Go task-agent families for evaluation. Their
    # explicit execution declarations still determine read/write admission;
    # this does not admit similarly named Zen endpoints or training contributors.
    if value.startswith('opencode-go/') and re.match(r'^(beam|longcat)([-_.]|$)', name):
        return True
    return re.search(r'(^|[-_])(longcat|iceman|flint|inkling|nemotron|beam)([-_.]|$)', name) is None


DEFAULT_POLICY = {"global": True, "globalRecheck": "2026-11-30", "extraUsage": False}


def model_eligible(model_id, policy=None, *, today=None):
    """Apply frozen desired state to a concrete identity; never probe account state.

    Missing policy is interpreted without mutating an old snapshot. The recheck
    date is exclusive: Go DeepSeek requires a renewed declaration on that date.
    """
    if not model_allowed(model_id):
        return False
    policy = DEFAULT_POLICY if policy is None else policy
    if type(policy) is not dict or set(policy) != set(DEFAULT_POLICY):
        return False
    if type(policy['global']) is not bool or policy['extraUsage'] is not False:
        return False
    try:
        deadline = date.fromisoformat(policy['globalRecheck'])
        if deadline.isoformat() != policy['globalRecheck']:
            return False
        current = date.today() if today is None else (date.fromisoformat(today) if type(today) is str else today)
        if type(current) is not date:
            return False
        return not model_id.lower().startswith(('opencode-go/deepseek-', 'opencode-go/longcat-')) or (policy['global'] and current < deadline)
    except (TypeError, ValueError):
        return False


def provider_for(alias):
    return 'opencode-go' if alias in GO_ALIASES else 'opencode-zen'


def go_free_model(model_id):
    """A Go "-free" endpoint: zero-cost unlimited Go capacity, ranked with free."""
    return isinstance(model_id, str) and model_id.startswith('opencode-go/') and model_id.endswith('-free')


def queue_rank(provider, billing, model_id=None):
    """Queue tier of one OpenCode candidate: free, Go, metered; native is 3."""
    if billing == 'free' or (provider == 'opencode-go' and billing == 'subscription' and go_free_model(model_id)):
        return 0
    if provider == 'opencode-go' and billing == 'subscription':
        return 1
    return 2 if billing == 'metered' else 3


# These are owner-selected execution budgets, not provider SLA or quota claims.
FLASH_GENERATION_SECONDS = 600
SLOW_GENERATION_SECONDS = 600
PACKET_PREPARATION_SECONDS = 30
TARGET_VERIFICATION_SECONDS = 3


def minimum_generation_seconds(model_id):
    """Budget by concrete identity; an alias cannot shorten a selected model below 600s.

    This function does not admit a model. Static and execution admission remain
    separate from dynamic eligibility.
    """
    if not isinstance(model_id, str) or not model_id.startswith(('opencode/', 'opencode-go/')):
        return 0
    name = model_id.rsplit('/', 1)[-1].lower()
    if name.startswith(('qwen', 'kimi')) or 'flash' not in name:
        return SLOW_GENERATION_SECONDS
    return FLASH_GENERATION_SECONDS


def generation_seconds(runtime, model_id, configured):
    """Preserve a larger configured budget; reject nonfinite/implicit limits."""
    if type(configured) is not int or not 1 <= configured <= 86400:
        raise ValueError('invalid-generation-budget')
    return max(configured, minimum_generation_seconds(model_id)) if runtime == 'opencode' else configured


# Installed repository review (Critic, --opencode-cli). Measured 2026-11-16:
# Go Flash reviewers take 5-7 s per turn but used 50-100 tool turns and hit
# the 600 s floor, discarding all work. These limits end an attempt early
# while keeping the 600 s envelope above as the outer admission bound.
REVIEW_AGENT = 'spine-critic-review'
REVIEW_STEP_BUDGET = 20           # OpenCode `steps`: the last step is text-only, not a kill.
FIRST_EVENT_SECONDS = 75          # No event at all: nothing generated, hand off early.
INACTIVITY_SECONDS = 120          # No new event between model steps (tools run here).
STEP_SECONDS = 240                # Silence inside one open model step. The CLI emits a
                                  # reasoning or text part only when it completes; a live
                                  # DeepSeek final step reasoned 122 s without an event.
# Live R3 run (7-file diff): completed attempts took 176-391 s, so a total
# below ~300 s would end working reviews before their forced final step.
REVIEW_GENERATION_SECONDS = {0: 300, 1: 300, 2: 420, 3: 480, 4: 600}
# Soft budget (v2): a progressing reviewer is stopped here and its session is
# finalized once with tools off, instead of discarding its work. Bench
# 2026-11-16: good runs answered in 86-230 s; one in four MiniMax low runs
# reasoned 60-100 s per step and never answered within 900 s.
REVIEW_SOFT_SECONDS = {0: 180, 1: 180, 2: 240, 3: 300, 4: 360}
FINALIZE_SECONDS = 120            # One tools-off continuation; a cached answer took 14 s.
FINALIZE_AGENT = 'spine-critic-finalize'
FINALIZE_PROMPT = ('Your review time is over and tools are disabled. Do not call tools. Reply now '
                   'with only the final JSON in the schema the task requested, based on what you '
                   'have already read. Name every changed file or caller you did not read as a '
                   'limitation, never as a reason to accept.')

# Per-stage wall clock for OpenCode candidates of one queued review stage. A
# new OpenCode attempt starts only if its soft budget and finalize fit before
# the cap; later OpenCode candidates are skipped (recorded, not dispatched) and
# the native reserve runs. At R3 this allows two full attempts.
REVIEW_STAGE_SECONDS = {0: 420, 1: 420, 2: 780, 3: 900, 4: 1080}

# Reasoning variants an OpenCode model accepts as `--model provider/model#variant`.
# Verified live 2026-11-16 (installed OpenCode 2.2.6): an unknown variant fails
# fast with provider.no-route "Variant unavailable". Shipped queue efforts must
# appear here (static test). At run time the effort is passed as given, so a
# stale entry or a changed model identity only makes OpenCode refuse the
# variant, which hands the task to the next route instead of stopping.
def review_variants():
    """The checked-in capability table (data, so model IDs stay out of code).

    Only the static shipped-queue check reads it; run time never does.
    """
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'configs' / 'opencode-variants.json'
    value = json.loads(path.read_text(encoding='utf-8'))
    if (type(value) is not dict or value.get('schema') != 1 or type(value.get('variants')) is not dict
            or any(type(k) is not str or type(v) is not list or not all(
                type(x) is str and re.fullmatch(r'[a-z]{1,16}', x) for x in v)
                for k, v in value['variants'].items())):
        raise ValueError('invalid-variant-table')
    return {model: tuple(names) for model, names in value['variants'].items()}



def model_variant(model_id, effort):
    """`model#variant` for a route effort, or the bare model for no effort."""
    if effort is None:
        return model_id
    if type(effort) is not str or re.fullmatch(r'[a-z]{1,16}', effort) is None:
        raise ValueError('invalid-model-variant')
    return model_id + '#' + effort


def review_budget(risk, *, explicit=None):
    """Risk-scaled limits for one installed repository-review attempt.

    The risk total never exceeds the per-model generation floor, so every
    existing envelope, admission and queue deadline still covers the attempt.
    The soft budget ends the reviewer's own work; the rest of the total is
    reserved for one tools-off finalize of the same session. A larger explicit
    owner budget (already capped by the caller at the route's granted
    generation time) replaces the total, keeps the finalize reserve and grows
    the soft budget and step cap in proportion, at most 200 steps.
    """
    if type(risk) is not int or risk not in REVIEW_GENERATION_SECONDS:
        raise ValueError('invalid-review-risk')
    if explicit is not None and (type(explicit) is not int or not 1 <= explicit <= 86400):
        raise ValueError('invalid-review-budget')
    total, steps = REVIEW_GENERATION_SECONDS[risk], REVIEW_STEP_BUDGET
    soft = REVIEW_SOFT_SECONDS[risk]
    if explicit is not None and explicit > total:
        steps = min(200, steps * explicit // total)
        soft = max(soft, explicit - (total - soft))
        total = explicit
    finalize = min(FINALIZE_SECONDS, total - soft)
    return {'generation_seconds': total,
            'soft_seconds': soft,
            'finalize_seconds': finalize,
            'first_event_seconds': min(FIRST_EVENT_SECONDS, soft),
            'inactivity_seconds': min(INACTIVITY_SECONDS, soft),
            'step_seconds': min(STEP_SECONDS, soft),
            'steps': steps}


REVIEW_BUDGET_KEYS = frozenset({'generation_seconds', 'soft_seconds', 'finalize_seconds',
                                'first_event_seconds', 'inactivity_seconds', 'step_seconds', 'steps'})


def validate_review_budget(value):
    """Callers may only shorten an attempt; every limit is a bounded integer.

    The soft budget plus the finalize reserve must fit inside the total, so a
    finalize never extends the attempt past its granted generation time.
    """
    if type(value) is not dict or set(value) != REVIEW_BUDGET_KEYS:
        raise ValueError('invalid-review-budget')
    if (any(type(value[key]) is not int for key in value)
            or not 1 <= value['generation_seconds'] <= 86400
            or not 1 <= value['soft_seconds'] <= value['generation_seconds']
            or not 0 <= value['finalize_seconds'] <= value['generation_seconds'] - value['soft_seconds']
            or not 1 <= value['first_event_seconds'] <= value['soft_seconds']
            or not 1 <= value['inactivity_seconds'] <= value['soft_seconds']
            or not 1 <= value['step_seconds'] <= value['soft_seconds']
            or not 1 <= value['steps'] <= 200):
        raise ValueError('invalid-review-budget')
    return dict(value)


def attempt_envelope_seconds(runtime, model_id, configured):
    """Whole attempt: preparation + generation + post-target verification.

    Preparation/verification are explicit extra allowances, not deductions from
    the generation floor. A whole-queue deadline is a distinct outer bound.
    """
    budget = generation_seconds(runtime, model_id, configured)
    return (budget + PACKET_PREPARATION_SECONDS + TARGET_VERIFICATION_SECONDS
            if runtime == 'opencode' else budget)
