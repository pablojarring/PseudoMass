#!/bin/sh
# Compila latex/main.tex con Docker (el servidor no tiene LaTeX).
# Uso, desde cualquier carpeta:  sh "Entregable2/version 3/scripts/compilar_latex_docker.sh"
#
# Imagen texlive-ieee:local = texlive/texlive:latest-medium + preprint (balance.sty), makecell,
# multirow e ieeetran, instalados uno por uno (si uno falla, tlmgr aborta todos). Se crea sola
# la primera vez (~15 min). threeparttable.sty viene de CTAN en scripts/tex_extra/, porque tlmgr
# no lo instala en esa imagen. Overleaf ya lo trae: no hay que subirlo.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
LATEX="$HERE/../latex"
IMG=texlive-ieee:local
if ! docker image inspect "$IMG" >/dev/null 2>&1; then
    docker rm -f texprep >/dev/null 2>&1 || true
    docker run --name texprep texlive/texlive:latest-medium sh -c \
        'for p in preprint makecell multirow ieeetran; do timeout 200 tlmgr install $p >/dev/null 2>&1 || true; done'
    docker commit texprep "$IMG" >/dev/null && docker rm texprep >/dev/null
fi
docker run --rm -u "$(id -u):$(id -g)" -e TEXINPUTS=.:/extra//: -v "$HERE/tex_extra:/extra:ro" \
    -v "$LATEX:/w" -w /w "$IMG" sh -c '
    rm -f main.aux main.bbl main.blg main.out main.log
    pdflatex -interaction=nonstopmode main >/dev/null; bibtex main | grep -iE "error|warning" || true
    pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null
    grep -E "^! |Warning.*(undefined|multiply)|Output written|Float too large" main.log | sort | uniq -c
    rm -f main.aux main.bbl main.blg main.out main.log'
