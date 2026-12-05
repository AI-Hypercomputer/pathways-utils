# Agent skills for the Pathways getting started sample

This folder holds a skill for AI coding agents, in the
[Agent Skills format](https://agentskills.io/specification). The repository
instructions for agents are in `AGENTS.md`, at the root of this sample.

## Layout

```text
.agents/
├── README.md
└── skills/
    └── pathways-getting-started/
        ├── SKILL.md
        ├── references/
        │   └── <phase>.md
        └── evals/
            └── trigger_evals.json
```

`pathways-getting-started` guides you through this sample one phase at a
time: concepts, setup, McJAX, Pathways, a profile, two slices, connecting
from your machine, and cleanup. The agent explains each concept when you need
it, shows each command that bills and runs it only after you say yes, and
checks the real output against the README. `SKILL.md` holds the rules and the
map of phases. Each file in `references/` covers one phase, and the agent
loads it when that phase starts. `evals/trigger_evals.json` lists prompts
that should and shouldn't load the skill.

The scripts create TPU slices that bill until you run `./scripts/cleanup.sh`.
The skill reminds you, and you stay in control of every command that bills.

## Using the skill

Run your agent from this sample's folder, `examples/getting_started`.

- **Codex:** discovers repository skills in `.agents/skills/`.
- **GitHub Copilot:** supports `.agents/skills/` as a repository skill
  location. Availability depends on the Copilot client and version.
- **Claude Code:** use the prompt below, or link the skill into your personal
  skills folder from this sample's folder:

  ```sh
  mkdir -p ~/.claude/skills
  ln -s "$PWD/.agents/skills/pathways-getting-started" ~/.claude/skills/pathways-getting-started
  ```

- **Any other agent:** ask it to read the skill:

  ```text
  Read .agents/skills/pathways-getting-started/SKILL.md and use it to guide me through this sample.
  ```

Then ask, for example, "Teach me Pathways with this sample" or "I already ran
setup, take me through the Pathways train run".

See the discovery documentation for
[Codex](https://developers.openai.com/codex/skills/),
[Claude Code](https://code.claude.com/docs/en/skills) and
[GitHub Copilot](https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/customize-cloud-agent/add-skills).
