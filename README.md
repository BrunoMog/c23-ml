# ML in C (C23)

Framework de Machine Learning construído do zero em **ISO C23**, com foco em entender na prática a ponte entre álgebra linear, *backpropagation*, layout de memória e engenharia de sistemas em C.

O projeto está na fase inicial: atualmente contém o módulo base de matrizes (`src/libs/matrix.h` e `src/libs/matrix.c`), infraestrutura de testes unitários com sanitizers e build via `Makefile`.

## Estrutura do projeto

```text
.
├── Makefile
├── src/
│   ├── libs/
│   │   ├── matrix.h
│   │   └── matrix.c
│   └── tests/
│       ├── test_harness.{h,c}
│       ├── test_oom_wrap.{h,c}
│       └── libs/matrix/
│           ├── matrix_test_utils.h
│           ├── test_matrix_lifecycle.c
│           ├── test_matrix_access.c
│           ├── test_matrix_math.c
│           ├── test_matrix_print.c
│           ├── test_matrix_main.c
│           └── math/
│               ├── math_test_utils.h
│               ├── test_matrix_add.c
│               ├── test_matrix_sub.c
│               ├── test_matrix_add_scalar.c
│               ├── test_matrix_mul_scalar.c
│               ├── test_matrix_mul.c
│               ├── test_matrix_transpose.c
│               └── test_matrix_hadamard.c
```

## Como compilar e testar

Requer um compilador com suporte a C23 (testado com GCC 16.2 e Clang 23.1) e linker compatível com `--wrap=calloc`:

```bash
make lib          # Compila build/matrix.o com -std=c23 e warnings rígidos
make test         # Executa os testes com ASan/UBSan e simulação de OOM
make test-release # Executa os testes em modo -O2 -DNDEBUG
make check-clang  # Valida compilação e testes com Clang + ASan/UBSan
make clean        # Remove build/
```

## Próximos passos

* [x] Completar testes de `matrix` (`test_matrix_access.c` e `src/tests/libs/matrix/math/`, incluindo propriedades algébricas)
* [ ] Implementar camadas densas, ativações e funções de perda (convenção `Z = XW + b`, `X` de shape `n × d`)
* [ ] Implementar *backpropagation*, *gradient checking* numérico e otimizador (SGD)
* [ ] Treinar um MLP de ponta a ponta (ex.: XOR e dataset tabular/MNIST pequeno)
