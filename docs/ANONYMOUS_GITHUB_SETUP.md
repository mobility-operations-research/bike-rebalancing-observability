# Anonymous GitHub setup

A neutral organization can hide public membership, but organization ownership alone does not anonymize commits or account activity. A repository uploaded through the GitHub web interface records the signed-in account as the commit author. For strict double-blind review, use a separate neutral account for repository creation and pushes.

## Recommended strict-anonymity workflow

1. Create a neutral GitHub account with no identifying profile information.
2. Enable email privacy and use its GitHub-provided `noreply` address for commits.
3. Create a neutral organization and keep membership private.
4. Create an empty public repository in the organization.
5. Initialize a new local Git history from this package.
6. Commit and push while authenticated as the neutral account.

## Existing-account organization workflow

This workflow hides the organization membership from the public organization page, but it should be treated as pseudonymous rather than strictly anonymous because public account activity may still connect the account to the repository.

1. Create the organization from the existing account.
2. Set organization membership visibility to **Private** under the organization's **People** tab.
3. Create an empty repository in the organization. Do not initialize it with a README, license, or `.gitignore`.
4. Do not upload files through the web interface. Create a clean local commit with unlinked author metadata:

```bash
git init
git config user.name "Anonymous Research Team"
git config user.email "anonymous-research@users.noreply.github.com"
git add .
git commit -m "Initial reproducibility package"
git branch -M main
git remote add origin https://github.com/ORGANIZATION/bike-rebalancing-observability.git
git push -u origin main
```

5. Check the public repository's commit, contributor, organization People, and profile activity pages before adding the URL to a blinded manuscript.

Repository transfer preserves previous commit metadata. A newly initialized history is therefore preferable to transferring a working repository.
