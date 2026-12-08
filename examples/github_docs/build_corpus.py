"""Build the help-centre corpus from the official GitHub Docs (https://docs.github.com).

GitHub Docs content is licensed under CC BY 4.0 (https://github.com/github/docs/blob/main/LICENSE).
The articles are written in Markdown with Liquid templating. This script resolves the templating for the
version a typical user sees (GitHub.com Free/Pro/Team, "fpt") and writes one clean Markdown file per article.

Usage (needs a checkout of github/docs; a sparse checkout of content/ + data/ is enough):

    git clone --depth 1 --filter=blob:none --sparse https://github.com/github/docs.git ghdocs
    git -C ghdocs sparse-checkout set content/authentication content/billing content/account-and-profile \\
        data/variables data/reusables data/features
    python tools/build_github_docs_corpus.py ghdocs

Outputs:
    examples/github_docs/corpus/<article>.md      one file per article (title, intro, body)
    examples/github_docs/corpus_sources.csv       article -> official URL, title, licence, source commit
"""
from __future__ import annotations

import argparse
import csv
import html
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
TARGET = "fpt"  # GitHub.com Free, Pro and Team plans

ARTICLES = [
    # Two-factor authentication
    "authentication/securing-your-account-with-two-factor-authentication-2fa/about-two-factor-authentication",
    "authentication/securing-your-account-with-two-factor-authentication-2fa/configuring-two-factor-authentication",
    "authentication/securing-your-account-with-two-factor-authentication-2fa/configuring-two-factor-authentication-recovery-methods",
    "authentication/securing-your-account-with-two-factor-authentication-2fa/accessing-github-using-two-factor-authentication",
    "authentication/securing-your-account-with-two-factor-authentication-2fa/recovering-your-account-if-you-lose-your-2fa-credentials",
    "authentication/securing-your-account-with-two-factor-authentication-2fa/changing-your-two-factor-authentication-method",
    "authentication/securing-your-account-with-two-factor-authentication-2fa/disabling-two-factor-authentication-for-your-personal-account",
    "authentication/securing-your-account-with-two-factor-authentication-2fa/about-mandatory-two-factor-authentication",
    "authentication/securing-your-account-with-two-factor-authentication-2fa/troubleshooting-two-factor-authentication-issues",
    # Passkeys
    "authentication/authenticating-with-a-passkey/about-passkeys",
    "authentication/authenticating-with-a-passkey/managing-your-passkeys",
    "authentication/authenticating-with-a-passkey/signing-in-with-a-passkey",
    # Account security
    "authentication/keeping-your-account-and-data-secure/creating-a-strong-password",
    "authentication/keeping-your-account-and-data-secure/updating-your-github-access-credentials",
    "authentication/keeping-your-account-and-data-secure/viewing-and-managing-your-sessions",
    "authentication/keeping-your-account-and-data-secure/verifying-new-devices-when-signing-in",
    "authentication/keeping-your-account-and-data-secure/sudo-mode",
    "authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens",
    "authentication/keeping-your-account-and-data-secure/token-expiration-and-revocation",
    "authentication/keeping-your-account-and-data-secure/preventing-unauthorized-access",
    "authentication/keeping-your-account-and-data-secure/switching-between-accounts",
    # SSH
    "authentication/connecting-to-github-with-ssh/about-ssh",
    "authentication/connecting-to-github-with-ssh/checking-for-existing-ssh-keys",
    "authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent",
    "authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account",
    "authentication/connecting-to-github-with-ssh/testing-your-ssh-connection",
    "authentication/connecting-to-github-with-ssh/working-with-ssh-key-passphrases",
    "authentication/connecting-to-github-with-ssh/managing-deploy-keys",
    "authentication/troubleshooting-ssh/error-permission-denied-publickey",
    "authentication/troubleshooting-ssh/error-key-already-in-use",
    "authentication/troubleshooting-ssh/using-ssh-over-the-https-port",
    "authentication/troubleshooting-ssh/recovering-your-ssh-key-passphrase",
    # Commit signing
    "authentication/managing-commit-signature-verification/about-commit-signature-verification",
    "authentication/managing-commit-signature-verification/generating-a-new-gpg-key",
    "authentication/managing-commit-signature-verification/signing-commits",
    # Billing
    "billing/get-started/how-billing-works",
    "billing/concepts/billing-cycles",
    "billing/concepts/impact-of-plan-changes",
    "billing/concepts/discounted-plans",
    "billing/how-tos/manage-plan-and-licenses/change-billing-cycle",
    "billing/how-tos/manage-plan-and-licenses/upgrade-plan",
    "billing/how-tos/manage-plan-and-licenses/downgrade-plan",
    "billing/reference/supported-payment-methods",
    "billing/how-tos/set-up-payment/manage-payment-info",
    "billing/how-tos/set-up-payment/redeem-coupon",
    "billing/how-tos/troubleshooting/declined-card",
    "billing/how-tos/troubleshooting/authorization-holds",
    "billing/how-tos/troubleshooting/locked-account",
    # Account and email
    "account-and-profile/concepts/username-changes",
    "account-and-profile/concepts/email-addresses",
    "account-and-profile/how-tos/email-preferences/verifying-your-email-address",
    "account-and-profile/how-tos/email-preferences/setting-a-backup-email-address",
    "account-and-profile/concepts/account-management",
]

PLATFORM_LABELS = {"mac": "On macOS", "windows": "On Windows", "linux": "On Linux",
                   "webui": "In the web interface", "cli": "With GitHub CLI"}


class LiquidResolver:
    def __init__(self, docs: Path) -> None:
        self.docs = docs
        self.var_cache: dict[str, dict] = {}
        self.feature_cache: dict[str, bool] = {}

    # ---------------------------------------------------------------- data lookups
    def variable(self, dotted: str) -> str:
        parts = dotted.split(".")
        # data/variables/<file>.yml, possibly nested in folders
        for i in range(1, len(parts)):
            f = self.docs / "data" / "variables" / Path(*parts[:i]).with_suffix(".yml")
            if f.exists():
                if f not in self.var_cache:
                    self.var_cache[f] = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
                value = self.var_cache[f]
                for p in parts[i:]:
                    value = value.get(p, "") if isinstance(value, dict) else ""
                return self.render(str(value))
        return ""

    def reusable(self, dotted: str) -> str:
        f = self.docs / "data" / "reusables" / Path(*dotted.split(".")).with_suffix(".md")
        if not f.exists():
            return ""
        return self.render(f.read_text(encoding="utf-8")).strip()

    def data(self, ref: str) -> str:
        kind, _, rest = ref.partition(".")
        return self.variable(rest) if kind == "variables" else self.reusable(rest) if kind == "reusables" else ""

    def feature(self, name: str) -> bool:
        if name not in self.feature_cache:
            f = self.docs / "data" / "features" / f"{name}.yml"
            ok = False
            if f.exists():
                versions = (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("versions", {})
                ok = TARGET in versions
            self.feature_cache[name] = ok
        return self.feature_cache[name]

    # ---------------------------------------------------------------- conditions
    def condition(self, expr: str) -> bool:
        tokens = expr.split()
        values: list[bool] = []
        ops: list[str] = []
        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t in ("and", "or"):
                ops.append(t)
                i += 1
                continue
            negate = False
            if t == "not":
                negate, i = True, i + 1
                t = tokens[i]
            if i + 2 < len(tokens) + 1 and i + 1 < len(tokens) and tokens[i + 1] in ("<", ">", "<=", ">=", "=", "==", "!="):
                val = t == TARGET  # version comparisons only apply to ghes: false for fpt
                i += 3
            else:
                val = t == TARGET if t in ("fpt", "ghec", "ghes", "ghae") else self.feature(t)
                i += 1
            values.append(not val if negate else val)
        if not values:
            return False
        result = values[0]
        for op, v in zip(ops, values[1:]):
            result = (result and v) if op == "and" else (result or v)
        return result

    # ---------------------------------------------------------------- rendering
    TAG = re.compile(r"\{%-?\s*(.*?)\s*-?%\}", re.S)

    def render(self, text: str) -> str:
        text = re.sub(r"\{%-?\s*comment\s*-?%\}.*?\{%-?\s*endcomment\s*-?%\}", "", text, flags=re.S)
        out: list[str] = []
        # stack of (active_parent, branch_taken, currently_active)
        stack: list[list[bool]] = []
        active = True
        pos = 0
        for m in self.TAG.finditer(text):
            if active:
                out.append(text[pos:m.start()])
            pos = m.end()
            tag = m.group(1).strip()
            name, _, arg = tag.partition(" ")
            if name in ("ifversion", "if"):
                cond = self.condition(arg) if name == "ifversion" else False
                stack.append([active, cond, active and cond])
                active = active and cond
            elif name in ("elsif", "elsifversion"):
                frame = stack[-1]
                cond = (not frame[1]) and self.condition(arg)
                frame[1] = frame[1] or cond
                active = frame[0] and cond
            elif name == "else":
                frame = stack[-1]
                active = frame[0] and not frame[1]
                frame[1] = True
            elif name == "endif":
                frame = stack.pop()
                active = frame[0]
            elif not active:
                continue
            elif name == "data":
                out.append(self.data(arg.strip()))
            elif name == "indented_data_reference":
                ref = arg.split()[0]
                spaces = int(re.search(r"spaces=(\d+)", arg).group(1)) if "spaces=" in arg else 0
                out.append("\n".join(" " * spaces + l for l in self.data(ref).splitlines()))
            elif name == "octicon":
                label = re.search(r'aria-label="([^"]*)"', arg)
                out.append(label.group(1) if label else "")
            elif name in PLATFORM_LABELS:
                out.append(f"\n{PLATFORM_LABELS[name]}:\n")
            # raw, endraw, endmac, rowheaders, ... : drop the tag, keep the content
        if active:
            out.append(text[pos:])
        return "".join(out)


def front_matter(raw: str) -> tuple[dict, str]:
    if raw.startswith("---"):
        _, fm, body = raw.split("---", 2)
        return yaml.safe_load(fm) or {}, body
    return {}, raw


def clean_markdown(text: str, title_of) -> str:
    # [AUTOTITLE](/path#anchor) -> the linked article's title
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)                     # HTML comments
    text = re.sub(r"^\s*\[[\w-]+\]:\s*\S+\s*$", "", text, flags=re.M)     # reference-style link definitions
    text = re.sub(r"\[([^\]]+)\]\[[\w-]+\]", r"\1", text)                  # [text][ref] -> text
    text = re.sub(r"\[AUTOTITLE\]\((/[^)#]*)(#[^)]*)?\)", lambda m: f"\"{title_of(m.group(1))}\"", text)
    def platform_spans(m: re.Match) -> str:
        names = []
        for n in re.findall(r'<span class="platform-[a-z]+">([^<]*)</span>', m.group(0)):
            if n not in names:
                names.append(n)
        return " / ".join(names)

    text = re.sub(r'(?:<span class="platform-[a-z]+">[^<]*</span>)+', platform_spans, text)
    text = re.sub(r"</?(?:span|div|kbd|code|br|a|img|em|strong)\b[^>]*>", "", text)  # leftover inline HTML
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                       # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)                   # links -> text
    text = re.sub(r"^(\s*)> \[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", lambda m: f"{m.group(1)}{m.group(2).title()}:",
                  text, flags=re.M)
    text = re.sub(r"^(\s*)>\s?", r"\1", text, flags=re.M)                  # blockquote markers
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)                          # bold
    text = re.sub(r"(?<![\w*])_([^_\n]+)_(?![\w*])", r"\1", text)           # italics
    text = re.sub(r"\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*", lambda m: f"{m.group(1).title()}: ", text)
    text = re.sub(r"^(\s*)(Note|Tip|Important|Warning|Caution): \n", r"\1\2:\n", text, flags=re.M)
    text = html.unescape(text)
    text = re.sub(r"^(\s*)(Note|Tip|Important|Warning|Caution):\s*\n\s*", r"\1\2: ", text, flags=re.M)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", type=Path, help="path to a github/docs checkout")
    ap.add_argument("--out", type=Path, default=ROOT / "corpus")
    args = ap.parse_args()

    resolver = LiquidResolver(args.docs)
    commit = subprocess.run(["git", "-C", str(args.docs), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    def title_of(path: str) -> str:
        p = path.strip("/")
        for cand in (args.docs / "content" / f"{p}.md", args.docs / "content" / p / "index.md"):
            if cand.exists():
                fm, _ = front_matter(cand.read_text(encoding="utf-8"))
                return resolver.render(str(fm.get("title", ""))).strip()
        return p.rsplit("/", 1)[-1].replace("-", " ").capitalize()

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.md"):
        old.unlink()
    rows, total_words = [], 0
    for art in ARTICLES:
        src = args.docs / "content" / f"{art}.md"
        fm, body = front_matter(src.read_text(encoding="utf-8"))
        title = resolver.render(str(fm["title"])).strip()
        intro = resolver.render(str(fm.get("intro", ""))).strip()
        body_md = clean_markdown(resolver.render(body), title_of)
        intro = clean_markdown(intro, title_of)
        doc = f"# {title}\n\n{intro}\n\n{body_md}\n"
        name = art.rsplit("/", 1)[-1] + ".md"
        (args.out / name).write_text(doc, encoding="utf-8")
        words = len(doc.split())
        total_words += words
        rows.append({"doc_id": name, "title": title, "url": f"https://docs.github.com/en/{art}",
                     "section": art.split("/")[0], "words": words, "license": "CC BY 4.0",
                     "source": f"github/docs@{commit[:12]}:content/{art}.md"})
    with (args.out.parent / "corpus_sources.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} articles ({total_words} words) to {args.out} from github/docs@{commit[:12]}")


if __name__ == "__main__":
    main()
