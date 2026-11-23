# SFT 实验报告的 LaTeX 源码

[PDF 审阅稿](main.pdf) 收录修订后的最终报告和配套说明。最终报告正文在
[reports/01-final-report.tex](reports/01-final-report.tex)，其余章节按原稿分文件保存。
GitHub 上可直接阅读 [Markdown 版最终实验报告](../25-final-report.md)。

用安装了中文支持的 TeX Live，在本目录从 `main.tex` 编译。第二遍更新目录和交叉引用。

```sh
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
```

在 Overleaf 中选择 XeLaTeX 和主文件 `main.tex`。
