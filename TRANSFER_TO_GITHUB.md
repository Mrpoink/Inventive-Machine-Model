# Transfer to personal private GitHub: Inventive Machine Model

This Cursor/Origin project can be copied to your personal GitHub as a **private** repo.

Suggested GitHub name (no spaces allowed): **`Inventive-Machine-Model`**  
Display name / description: **Inventive Machine Model**

Account this cloud agent sees connected: **`Mrpoink`** (also `brandon-enclavia`). Use whichever you want as owner.

## On your machine (recommended)

### 1. Create the empty private repo
GitHub → New repository → name `Inventive-Machine-Model` → **Private** →  
**do not** add README / .gitignore / license (empty repo).

### 2. Pull this project, then push to GitHub

If you already cloned the Cursor/Origin remote:

```bash
cd /path/to/this/repo
git pull origin main

git remote add github git@github.com:Mrpoink/Inventive-Machine-Model.git
# or HTTPS:
# git remote add github https://github.com/Mrpoink/Inventive-Machine-Model.git

git push -u github main
```

Replace `Mrpoink` if you create it under a different account.

### 3. Optional: make GitHub the default remote

```bash
git remote rename origin cursor-origin
git remote rename github origin
git push -u origin main
```

## From the bundle (no Origin remote needed)

A full bundle is also available from the cloud agent artifacts as  
`Inventive-Machine-Model.bundle`.

```bash
git clone Inventive-Machine-Model.bundle Inventive-Machine-Model
cd Inventive-Machine-Model
git remote remove origin   # bundle remote
git remote add origin git@github.com:Mrpoink/Inventive-Machine-Model.git
git push -u origin main
```

## Note
The cloud agent **cannot** create a private GitHub repo or push to GitHub without your local `gh` / SSH / HTTPS credentials. Creating the empty private repo + one `git push` on your machine completes the transfer.
