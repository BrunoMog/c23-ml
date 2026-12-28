# ML in C (C23)

Framework de Machine Learning construído do zero em **ISO C23**, com foco em entender na prática a ponte entre álgebra linear, *backpropagation*, layout de memória e engenharia de sistemas em C.

O projeto está na fase inicial: atualmente contém os módulos base de matrizes (`src/libs/matrix.{h,c}`) e geração determinística de números pseudoaleatórios (`src/libs/rng.{h,c}` — SplitMix64, Xoshiro256** e método polar de Marsaglia), além de infraestrutura de testes unitários com sanitizers e build via `Makefile`.

## Estrutura do projeto

```text
.
├── Makefile
├── src/
│   ├── libs/
│   │   ├── matrix.{h,c}
│   │   └── rng.{h,c}
│   └── tests/
│       ├── test_harness.{h,c}
│       ├── test_oom_wrap.{h,c}
│       └── libs/
│           ├── matrix/
│           │   ├── matrix_test_utils.h
│           │   ├── test_matrix_lifecycle.c
│           │   ├── test_matrix_access.c
│           │   ├── test_matrix_math.c
│           │   ├── test_matrix_print.c
│           │   ├── test_matrix_main.c
│           │   └── math/
│           │       ├── math_test_utils.h
│           │       ├── test_matrix_add.c
│           │       ├── test_matrix_sub.c
│           │       ├── test_matrix_add_scalar.c
│           │       ├── test_matrix_mul_scalar.c
│           │       ├── test_matrix_mul.c
│           │       ├── test_matrix_transpose.c
│           │       ├── test_matrix_hadamard.c
│           │       ├── test_matrix_add_row_vec.c
│           │       ├── test_matrix_apply.c
│           │       └── test_matrix_sum_rows.c
│           └── rng/
│               ├── rng_test_utils.h
│               ├── test_rng_lifecycle.c
│               ├── test_rng_sampling.c
│               ├── test_rng_fill.c
│               └── test_rng_main.c
```

## Como compilar e testar

Requer um compilador com suporte a C23 (testado com GCC 16.2 e Clang 23.1) e linker compatível com `--wrap=calloc`:

```bash
make lib          # Compila build/matrix.o e build/rng.o com -std=c23 e warnings rígidos
make test         # Executa as suítes de matrix e rng com ASan/UBSan e simulação de OOM
make test-release # Executa as suítes em modo -O2 -DNDEBUG
make check-clang  # Valida compilação e testes com Clang + ASan/UBSan
make clean        # Remove build/
```

## Próximos passos

* [x] Módulo base `matrix` e suíte de testes unitários (incluindo propriedades algébricas e extensões para MLP)
* [x] Módulo determinístico `rng` (uniforme e normal) e suíte de testes unitários
* [ ] Implementar módulo de funções de ativação (`activation`), camadas densas (`dense_layer`) e forward de MLP (convenção `Z = XW + b`, `X` de shape `n × d`)
* [ ] Implementar funções de perda, *backpropagation*, *gradient checking* numérico e otimizador (SGD)
* [ ] Treinar um MLP de ponta a ponta (ex.: XOR e dataset tabular/MNIST pequeno)
