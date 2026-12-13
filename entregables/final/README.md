# Documento final (12/12/2026)

`latex/main.tex` y `latex/main.pdf` son el documento final de la tesis. Parte de la versión 3 del entregable 3
(`entregables/entregable3/` en la etiqueta `v1.0-tesis`) con los cambios de `EntregableFinal/registro_cambios.md` (fuera del repositorio):

- cascada de referencia descrita tal como es (dos de sus doce detectores usaron cajas de VinDr-Mammo);
- ventana de la Fase 2 de 2 veces la caja (no 3), reajuste de cajas descrito y Platt con logit;
- subsección III-D con los experimentos de selección (Tabla II), la regla de los cuatro detectores sobre 21 candidatos y la
  comparación de calibradores (Tabla III, `scripts/estudios/calibracion.py`, solo validación);
- tabla de bases con el tamaño de imagen, objetivo y contribuciones de la defensa, y sección de disponibilidad del código.

Ninguna cifra de prueba cambia. Comprobar las cifras y compilar:

```bash
python scripts/documento/verificar_documento.py              # lee este main.tex por defecto
scripts/documento/figuras.sh /tmp/figuras entregables/final/latex/images
sh entregables/final/scripts/compilar_latex_docker.sh        # Docker; el servidor no tiene LaTeX
```
