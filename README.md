# ML in C (C23)

Framework de Machine Learning construído do zero em **ISO C23**, com foco em entender na prática a ponte entre álgebra linear, *backpropagation*, layout de memória e engenharia de sistemas em C.

O projeto está na fase inicial: atualmente contém o módulo base de matrizes (`matrix.h` e `matrix.c`), com gerenciamento explícito de memória e tratamento estruturado de erros.

## Decisões de arquitetura

| Aspecto | Escolha atual | Motivação |
| :--- | :--- | :--- |
| Padrão | ISO C23 (`-std=c23`) | `nullptr`, `bool`, `[[nodiscard]]`, `enum : int` e `<stdckdint.h>` nativos |
| Precisão | `double` | Mais margem numérica para validação e *gradient checking* futuro |
| Encapsulamento | *Opaque struct* + *flexible array member* | Uma única alocação por matriz e invariantes protegidos (`rows`, `cols`, `data[]`) |
| Layout | Buffer contíguo 1D (*row-major*) | Localidade de cache e indexação simples (`row × cols + col`) |
| Alocação | `calloc` / `free` padrão | Controle explícito de ciclo de vida e boa visibilidade com sanitizers |
| Erros | `MatStatus` (`enum : int`) + `[[nodiscard]]` | Erros explícitos e testáveis, sem depender de `assert` para contrato público |

## Módulo `matrix`

Funções atualmente declaradas em [`matrix.h`](matrix.h) e implementadas em [`matrix.c`](matrix.c):

* **Ciclo de vida:** `mat_create`, `mat_free`
* **Consulta e acesso:** `mat_rows`, `mat_cols`, `mat_get`, `mat_set`, `mat_fill`, `mat_copy`
* **Operações matemáticas:** `mat_add`, `mat_sub`, `mat_hadamard`, `mat_add_scale`, `mat_mul_scale`, `mat_mul`, `mat_transpose`
* **Diagnóstico:** `mat_status_str`

### Detalhes de contrato

* `mat_create` verifica *overflow* com `ckd_mul` e `ckd_add`, inicializa os dados com zero (`calloc`) e garante `*out = nullptr` em caso de falha.
* `mat_add`, `mat_sub` e `mat_hadamard` permitem execução *in-place* (ex.: `out == a`).
* `mat_copy`, `mat_mul` e `mat_transpose` rejeitam aliasing entre saída e entrada (`MAT_ERR_ALIASING`) e usam `restrict`.
* `mat_set`, `mat_fill`, `mat_add_scale` e `mat_mul_scale` rejeitam valores não finitos (`NaN` e `±Inf`) via `isfinite`.

## Como compilar

Requer um compilador com suporte a C23 (testado com GCC 16.2):

```bash
gcc -std=c23 -Wall -Wextra -Wpedantic -Wconversion -c matrix.c -o matrix.o
```

Para uso durante desenvolvimento e testes com sanitizers:

```bash
gcc -std=c23 -Wall -Wextra -Wpedantic -Wconversion -fsanitize=address,undefined matrix.c seu_teste.c -lm -o test_matrix
```

## Próximos passos

* [ ] Adicionar suíte de testes unitários para o módulo `matrix` (casos válidos, bordas, erros e ASan/UBSan)
* [ ] Criar `Makefile` para build e execução de testes
* [ ] Implementar camadas densas, ativações e funções de perda
* [ ] Implementar *backpropagation*, *gradient checking* numérico e otimizador (SGD)
* [ ] Treinar um MLP de ponta a ponta (ex.: XOR e dataset tabular/MNIST pequeno)
