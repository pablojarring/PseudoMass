# proposed_method/end_to_end/ — Compartido

Une los dos módulos en un solo sistema: imagen → hallazgos → informe.

- Aquí **no** se reimplementa nada de visión ni de lenguaje: solo se llama a lo que
  ya existe en `vision/src/` y `language/src/`.
- Cada config dice qué experimento de visión y cuál de lenguaje se combinan:

```yaml
# configs/e2e001.yaml
vision_experiment: vis003
language_experiment: lang002
split: test
```

## Registro de experimentos

| ID     | Visión | Lenguaje | Resultado principal |
|--------|--------|----------|---------------------|
| e2e001 | vis... | lang...  | [...]               |
