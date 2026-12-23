# Git repository guide: what belongs where

This folder is currently a local project, not a Git repository. The .gitignore is a conservative allowlist; it does not delete or move files. Git ignores are not access control and cannot remove information from files or Git history. Review every staged file before the first commit and before any sharing. Do not use git add -f on protected files.

## Candidate files for Git, after review

- .gitignore and requirements.txt.
- Selected Python source and tests in code/ used for training, visualisation, reporting and preparation. Only files explicitly allowed by .gitignore will be proposed for tracking.
- This guide. A shareable README and sanitized example dataset configuration should be prepared and checked before inviting collaborators.

Code may still contain local paths, names, study details or session identifiers. Review its contents and permission to share even in a private repository. A permitted private remote must be selected with the research team before any push.

## Keep local and outside Git

- data/ and raw_exports/: source videos, masks, patient/session mappings and manifest files.
- runs/: prepared frames, visualisations, reports, metrics and trained weights. Checkpoints may embed metadata and have separate ownership/permission requirements.
- archive/: backups that may contain old code, paths or sensitive material; never assume backups are safe.
- .venv/, .vscode/, generated HTML dashboards, index JSON files and session shortcuts. Some dashboards include research images or local paths.
- docs/ and README.md: held out pending individual review for identifiers, screenshots, academic content and sharing rights.
- SSH credentials, environment files, access tokens, logs, screenshots and patient information anywhere in the tree.

## Before creating or sharing a repository

1. Confirm the correct GitHub identity and ask the project custodian which code and derived artifacts may be shared, including to a private repository.
2. Review each proposed file, including embedded paths, references and sample data. Update allowed files only after review.
3. Initialise a local repository only when ready. Check `git status --short --untracked-files=all` and verify exclusions using `git check-ignore -v` for representative data files, outputs, archives and credentials.
4. Stage explicitly named, reviewed files. Inspect `git diff --cached` and `git diff --cached --name-only` before the first commit. Never assume .gitignore retroactively untracks a committed file.
5. Create a private remote and connect/push only after the user chooses the account and authorises publication. If anything sensitive is accidentally committed or pushed, alert the project custodian and follow their incident process; simply deleting it later does not erase Git history.

## Current data workflow

New complete exports stay under data/raw_exports, one versioned folder per session. Confirm patient identities and permissions, then audit and prepare a versioned training/validation dataset. Patient-level test data stays reserved and is not included in model selection. See docs/ADDING_PATIENTS_AND_COMPARING.md locally for the current workflow.
