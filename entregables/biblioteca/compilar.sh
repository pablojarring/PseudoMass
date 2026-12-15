#!/bin/sh
# Compila la version de biblioteca USFQ en espanol (latex/main.tex) con Docker, porque el servidor no tiene LaTeX.
# Uso, desde cualquier carpeta:  sh entregables/biblioteca/compilar.sh
# Deja el PDF en entregables/biblioteca/Tesis_Biblioteca_PabloJarrin.pdf (fuera de git).
# La imagen texlive-ieee:local es la de los entregables (entregables/final/scripts/compilar_latex_docker.sh).
# No trae biblatex-apa ni csquotes: se copiaron de CTAN a tex_extra/ (biblatex-apa 9.21, csquotes 5.2) y se
# agregan con TEXINPUTS. En Overleaf compila tal cual con pdfLaTeX + Biber (ya tiene esos paquetes).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
docker run --rm -u "$(id -u):$(id -g)" -v "$HERE/latex:/w" -v "$HERE/tex_extra:/extra:ro" -w /w \
  -e TEXINPUTS=.:/extra//: texlive-ieee:local sh -c '
    rm -f main.aux main.bbl main.bcf main.blg main.out main.log main.toc main.lot main.lof main.run.xml
    pdflatex -interaction=nonstopmode main >/dev/null || true
    biber --quiet main | grep -iE "error|warn" || true
    pdflatex -interaction=nonstopmode main >/dev/null || true; pdflatex -interaction=nonstopmode main >/dev/null || true
    grep -E "^! |Warning.*(undefined|multiply)|Output written|Float too large|Overfull|Citation .* undefined|empty bibliography" main.log | sort | uniq -c
    grep AJUSTAR main.log
    rm -f main.aux main.bbl main.bcf main.blg main.out main.toc main.lot main.lof main.run.xml'
mv "$HERE/latex/main.pdf" "$HERE/Tesis_Biblioteca_PabloJarrin.pdf"
echo "PDF: $HERE/Tesis_Biblioteca_PabloJarrin.pdf"
