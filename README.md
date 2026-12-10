# Hosting & Previewing the SO-101 RL Course Website

[← Back to Course Home](index.md)

This directory (`d:\RL\course\`) is a complete, static-site-ready Markdown course. It supports **two zero-friction deployment modes**:
1. **Docsify (Zero Build Step)**: Uses `index.html` + `_sidebar.md` directly—just serve the folder!
2. **MkDocs Material (Static HTML Build)**: Uses `mkdocs.yml` if you prefer pre-compiled static HTML.

---

## 1. Preview Locally in 10 Seconds (Docsify)

Open PowerShell or a terminal in `d:\RL\course\` and run:

```powershell
cd d:\RL\course
python -m http.server 8000
```

Then open **http://localhost:8000** in your browser. KaTeX equations, Mermaid diagrams, full-text search, and code syntax highlighting load automatically.

> **Tip**: Do not open `index.html` via `file://` directly, because browser CORS policies block `fetch()` for `.md` files unless served over HTTP.

---

## 2. Host Free on GitHub Pages (Recommended)

1. Initialize a Git repo inside `d:\RL\course\` (or copy the `course/` contents to a new GitHub repository):
   ```powershell
   cd d:\RL\course
   git init
   git add .
   git commit -m "Publish SO-101 RL Course"
   ```
2. Push to GitHub (`main` branch).
3. In your GitHub repo go to **Settings → Pages → Build and deployment**:
   - **Source**: `Deploy from a branch`
   - **Branch**: `main` / `/ (root)`
4. Within 1–2 minutes your course is live at `https://<your-username>.github.io/<repo-name>/`.
   - Note: All links in this course are **relative** (never leading `/`), so GitHub Pages project subpaths work out of the box.

---

## 3. Host on Netlify or Vercel (Drag-and-Drop or CLI)

- **Netlify Drop**: Drag the entire `d:\RL\course\` folder onto [app.netlify.com/drop](https://app.netlify.com/drop). Done!
- **Vercel**:
  ```bash
  npx vercel d:\RL\course --prod
  ```

---

## 4. Optional: Build with MkDocs Material

If you prefer a compiled static site instead of Docsify:

```bash
pip install mkdocs-material pymdown-extensions
cd d:\RL\course
mkdocs serve       # local preview at http://127.0.0.1:8000
mkdocs build       # outputs static HTML to ./site/
mkdocs gh-deploy   # deploys directly to GitHub Pages gh-pages branch
```
