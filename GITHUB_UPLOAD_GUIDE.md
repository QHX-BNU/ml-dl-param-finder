# GitHub 上传操作指南

本文档指导你将 `ml-dl-param-finder` 项目上传到 GitHub。

---

## 前置准备

### 1. 确认已安装 Git

```bash
git --version
```

如果没有安装，请参考 https://git-scm.com/downloads

### 2. 确认已有 GitHub 账号

如果没有，请到 https://github.com/signup 注册。

---

## 操作步骤

### Step 1: 在 GitHub 上创建仓库

1. 登录 GitHub，点击右上角 **"+"** → **"New repository"**
2. 填写信息：
   - **Repository name**: `ml-dl-param-finder`
   - **Description**: `Automatic hyperparameter search for ML and DL models using Optuna`
   - **Visibility**: 选择 Public 或 Private
   - **不要勾选** "Add a README file"（我们已有 README.md）
   - **不要勾选** "Add .gitignore"（我们已有 .gitignore）
   - **License**: 选择 MIT（可选）
3. 点击 **"Create repository"**

### Step 2: 初始化本地仓库并上传

在项目目录下执行以下命令：

```bash
# 进入项目目录
cd /data/quehuixing/browser/ml-dl-param-finder

# 初始化 Git 仓库
git init

# 添加所有文件到暂存区
git add .

# 确认将要提交的文件（检查是否有不该提交的文件）
git status

# 首次提交
git commit -m "feat: initial MVP with ML/DL hyperparameter search

- RandomForestClassifier with Optuna search
- PyTorch TabularMLP with Optuna search
- Experiment tracking and artifact saving
- Smoke tests and sample data generation"

# 设置默认分支名为 main
git branch -M main

# 添加远程仓库（替换 YOUR_USERNAME 为你的 GitHub 用户名）
git remote add origin https://github.com/YOUR_USERNAME/ml-dl-param-finder.git

# 推送到 GitHub
git push -u origin main
```

### Step 3: 验证上传成功

1. 打开浏览器访问 `https://github.com/YOUR_USERNAME/ml-dl-param-finder`
2. 确认所有文件已正确上传
3. 确认 README.md 能正确渲染

---

## 上传前检查清单

在执行 `git add .` 之前，请确认以下文件 **不会** 被提交（已被 .gitignore 排除）：

| 文件/目录 | 状态 | 说明 |
|-----------|------|------|
| `__pycache__/` | 排除 | Python 编译缓存 |
| `outputs/` | 排除 | 运行时生成的实验结果 |
| `data/sample_classification.csv` | 排除 | 运行时生成的样本数据 |
| `.pytest_cache/` | 排除 | pytest 缓存 |
| `venv/` | 排除 | 虚拟环境 |
| `.vscode/` / `.idea/` | 排除 | IDE 配置 |

以下文件 **应该** 被提交：

| 文件 | 说明 |
|------|------|
| `README.md` | 项目说明文档 |
| `requirements.txt` | 依赖列表 |
| `.gitignore` | Git 忽略规则 |
| `CLAUDE.md` | 项目架构和约束 |
| `src/` | 所有源代码 |
| `configs/` | YAML 配置文件 |
| `scripts/` | 工具脚本 |
| `tests/` | 测试代码 |
| `outputs/.gitkeep` | 保留 outputs 目录 |
| `data/README.md` | data 目录说明 |

---

## 常见问题

### Q: 推送时提示权限错误？

```bash
# 方案1: 使用 Personal Access Token
# GitHub → Settings → Developer settings → Personal access tokens → Generate new token
# 勾选 repo 权限，复制 token

# 方案2: 使用 SSH
ssh-keygen -t ed25519 -C "your_email@example.com"
# 将 ~/.ssh/id_ed25519.pub 内容添加到 GitHub → Settings → SSH keys
git remote set-url origin git@github.com:YOUR_USERNAME/ml-dl-param-finder.git
```

### Q: 不小心提交了 outputs/ 或 .csv 文件？

```bash
# 从 Git 历史中移除（但保留本地文件）
git rm -r --cached outputs/
git rm --cached data/sample_classification.csv
git commit -m "chore: remove generated files from tracking"
git push
```

### Q: 如何更新已上传的项目？

```bash
# 修改代码后
git add .
git commit -m "描述你的修改"
git push
```

### Q: 如何添加 collaborator？

1. 打开仓库页面 → **Settings** → **Collaborators**
2. 点击 **Add people**，输入对方用户名或邮箱
3. 对方会收到邀请邮件

---

## 推荐的提交规范

使用语义化提交信息：

| 前缀 | 用途 | 示例 |
|------|------|------|
| `feat:` | 新功能 | `feat: add XGBoost model support` |
| `fix:` | 修复 Bug | `fix: handle missing values in preprocessing` |
| `docs:` | 文档更新 | `docs: update README with new config options` |
| `refactor:` | 代码重构 | `refactor: simplify search runner logic` |
| `test:` | 测试相关 | `test: add unit tests for splitter` |
| `chore:` | 杂项 | `chore: update dependencies` |

---

## 后续建议

上传成功后，可以考虑：

1. **添加 GitHub Actions CI**：自动运行 pytest
2. **添加 Issues 模板**：标准化 Bug 报告和功能请求
3. **添加 CONTRIBUTING.md**：贡献指南
4. **添加 LICENSE 文件**：如果选了 MIT license
5. **创建 Release**：标记版本号（如 v0.1.0）
