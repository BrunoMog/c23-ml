# ML in C (C23)

Framework de Machine Learning construído do zero em **ISO C23**, com foco em entender na prática a ponte entre álgebra linear, *backpropagation*, layout de memória e engenharia de sistemas em C.

O projeto está na fase inicial: atualmente contém os módulos base de matrizes (`src/libs/matrix.{h,c}`), geração determinística de números pseudoaleatórios (`src/libs/rng.{h,c}` — SplitMix64, Xoshiro256** e método polar de Marsaglia), funções de ativação (`src/libs/activation.{h,c}` — Identity, ReLU, Sigmoid e Tanh, com derivadas em relação a `z`) e camadas densas (`src/libs/dense_layer.{h,c}` — inicialização He/Xavier e forward `Z = XW + b` com zero alocações), além de infraestrutura de testes unitários com sanitizers e build via `Makefile`.

## Estrutura do projeto

```text
.
├── Makefile
└── src/
    ├── libs/
    │   ├── matrix.{h,c}
    │   ├── rng.{h,c}
    │   ├── activation.{h,c}
    │   └── dense_layer.{h,c}
    └── tests/              # Suítes de testes unitários, harness e simulação de OOM
```

## Como compilar e testar

Requer um compilador com suporte a C23 (testado com GCC 16.2 e Clang 23.1) e linker compatível com `--wrap=calloc`:

```bash
make lib          # Compila build/{matrix,rng,activation,dense_layer}.o com -std=c23 e warnings rígidos
make test         # Executa as suítes de testes com ASan/UBSan e simulação de OOM
make test-release # Executa as suítes em modo -O2 -DNDEBUG
make check-clang  # Valida compilação e testes com Clang + ASan/UBSan
make clean        # Remove build/
```

## Próximos passos

* [x] Módulo base `matrix` e suíte de testes unitários (incluindo propriedades algébricas e extensões para MLP)
* [x] Módulo determinístico `rng` (uniforme e normal) e suíte de testes unitários
* [x] Módulo de funções de ativação (`activation`) com forward, derivadas e suíte de testes unitários
* [x] Módulo de camadas densas (`dense_layer`) com inicialização He/Xavier, forward sem alocações e suíte de testes unitários
* [ ] Implementar módulo `mlp` (forward de ponta a ponta com convenção `Z = XW + b`, `X` de shape `n × d`)
* [ ] Implementar funções de perda, *backpropagation*, *gradient checking* numérico e otimizador (SGD)
* [ ] Treinar um MLP de ponta a ponta (ex.: XOR e dataset tabular/MNIST pequeno)
