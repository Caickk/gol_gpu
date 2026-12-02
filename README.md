# Game of Life em OpenCL: como executar o `run_all.sh`

O `run_all.sh` compila, executa, mede e gera as tabelas do Trabalho 4 (Programação para GPU, TEC508/PGCC011). Ele funciona em GPU NVIDIA, Intel, AMD ou mesmo em CPU via OpenCL; as partes exclusivas da NVIDIA (`nvidia-smi`) são puladas quando não existem.

## Arquivos necessários (mesmo diretório)

| Arquivo | Função |
|---|---|
| `gol.c` | versão serial (baseline) |
| `gol_opencl.c` | programa host OpenCL |
| `gol_kernel.cl` | kernels (`evolve` e `copy_back`) |
| `run_all.sh` | script de execução |

## Requisitos

- `gcc`, `python3` e `/usr/bin/time` (pacote `time`)
- Header e loader OpenCL: `ocl-icd-opencl-dev`
- Driver OpenCL do seu dispositivo (NVIDIA, Intel NEO, AMD...). Para testar sem GPU: `pocl-opencl-icd`
- Opcionais: `clinfo` e `nvidia-smi`

```bash
chmod +x run_all.sh
```

## Teste rápido (poucos segundos)

Antes de rodar a bateria completa, confirme que tudo funciona com parâmetros pequenos:

```bash
W=64 H=64 ITER=60 REPS=2 LOCAL_LIST="32 64" VAL_CASES="16x16x10 7x5x51" \
SWEEP_SIZES="16 32 64" SWEEP_ITER=20 ./run_all.sh all
```

## Execução completa

Os padrões são grade 500×500 e 50000 iterações (50001 gerações). O baseline serial leva pelo menos 200 s, então rode em segundo plano:

```bash
nohup ./run_all.sh > run_all.out 2>&1 &
tail -f run_all.out
```

## Executar só uma parte

```bash
./run_all.sh 3.2.3              # só /usr/bin/time (seção 3.2.3)
./run_all.sh localsize          # só variação do local size
./run_all.sh serial measure     # várias etapas
./run_all.sh tables             # regera tabelas e README sem executar nada
./run_all.sh help               # mostra a lista de etapas
```

| Etapa | Seção / passo | O que faz |
|---|---|---|
| `env` | 8 / r2 | clinfo, vendors, lscpu, nvidia-smi |
| `build` | 3.1 / r3 | compila serial e OpenCL |
| `serial` | 3.1.1 / r1 | baseline serial |
| `valid` | r4 | compara a grade final com o serial |
| `measure` | 3.2.1, 3.2.2 / r5 | tempo de kernel (eventos) e total (host) |
| `time` | 3.2.3 | `/usr/bin/time -v` |
| `localsize` | 3.3 / r6 | local size de 32 a 512 |
| `occupancy` | 3.4 / r7 | limites do dispositivo e ocupação teórica |
| `opt` | 3.5 / r8 | variantes de kernel (otimizações), se existirem |
| `metrics` | 3.6 / r9 | bandwidth, GIOPS e speedup (usa dados já coletados) |
| `compare` | 3.7 / r10 | varredura de N, crossover e tabela comparativa |
| `monitor` | 3.8 / r11 | `nvidia-smi dmon` (só NVIDIA) |
| `tables` | - | regera tabelas e README |
| `all` | - | todas, na ordem acima |

Cada etapa pode ser indicada pelo nome, pelo número da seção ou por `rN` (número do passo do roteiro).

Dica: `metrics` não executa o programa; ela calcula a partir dos dados de `serial`, `measure` e `localsize`. Rode essas etapas antes.

## Variáveis úteis

Defina antes do comando, por exemplo `REPS=5 ./run_all.sh localsize`.

| Variável | Padrão | Significado |
|---|---|---|
| `W`, `H`, `ITER` | 500, 500, 50000 | grade e iterações do problema base |
| `REPS` | 3 | repetições por configuração (média e desvio) |
| `LOCAL_LIST` | `32 64 128 256 512` | local sizes testados |
| `LOCAL_DEFAULT` | 256 | local size das demais etapas |
| `SWEEP_SIZES` / `SWEEP_ITER` | `32 ... 4096` / 100 | grades e gerações do crossover |
| `GOL_PLATFORM` / `GOL_DEVICE` | primeira GPU | escolhe plataforma e dispositivo OpenCL por índice |
| `OUT` | `./resultados` | diretório de saída |
| `PEAK_BW_GBS`, `PEAK_GOPS` | 672 / 16300 (só TITAN RTX) | picos para os percentuais em outros dispositivos |
| `MAX_THREADS_PER_CU`, `MAX_WG_PER_CU`, `REGS_PER_CU`, `KERNEL_REGS` | vazio | dados para a ocupação teórica em dispositivos não-NVIDIA |
| `OPS_PER_CELL` | 70 | modelo de contagem de operações inteiras (GIOPS) |

Para escolher outro dispositivo, veja os índices impressos pelo programa (ou por `clinfo`) e use, por exemplo, `GOL_PLATFORM=1 GOL_DEVICE=0 ./run_all.sh all`.

## Comparação com OpenMP e MPI

O arquivo `dados_anteriores.conf` é criado na primeira execução. Preencha os tempos (wall-clock, em segundos) e regere as tabelas:

```
OPENMP_WALL_S=123.4
MPI_WALL_S=98.7
```

```bash
./run_all.sh tables
```

Campos vazios aparecem como `⟨preencher⟩` na tabela final. Compare sempre na mesma máquina e com os mesmos parâmetros.

## Onde ficam os resultados

```
resultados/
├── README.md                 relatório geral com todas as tabelas
├── tabelas/                  um .md por seção
├── csv/                      dados para gráficos
├── 00_ambiente ... 11_monitoramento/   saídas brutas e logs de cada etapa
├── bin/                      executáveis compilados
├── parametros.txt            parâmetros da última execução
└── comandos_executados.log   log de tudo que foi executado
```

## Problemas comuns

- **`fatal error: CL/cl.h`**: instale `ocl-icd-opencl-dev` ou use `OCL_CFLAGS=-I/caminho/include`.
- **Nenhuma plataforma OpenCL**: confira `ls /etc/OpenCL/vendors/` (deve ter o `.icd` do seu driver) e rode `clinfo`.
- **`/usr/bin/time` ausente**: instale o pacote `time`.
- **Local size 512 marcado como inválido**: o dispositivo (comum em Intel/AMD) limita o work-group; a tabela registra isso e o script segue.
- **Ocupação com `n/d`**: em dispositivos não-NVIDIA, informe `MAX_THREADS_PER_CU` e as demais variáveis de ocupação.
- **Poucas amostras no `monitor`**: aumente `MON_ITER` e `MON_REPEAT`, pois o `nvidia-smi dmon` amostra a cada 1 s.


# Game of Life em OpenCL: Resultados
## 1. Ambiente e hardware (Seção 8)
 
| Característica | Intel Iris Xe Graphics | AMD Radeon 610M |
|---|---|---|
| Plataforma / OpenCL | Intel NEO (3.0) | Rusticl (3.0) |
| Compute Units | 80 (EUs / 5 DSS) | 2 CUs (128 SPs) |
| Max Work-Group Size | 512 | 1024 |
| Múltiplo preferido | 32 | 64 |
| Memória Local / Global | 64 KB / 9,86 GiB | 64 KB / 8,44 GiB |
| Pico BW / FP32 | 42,67 GB/s / 1664 GFLOPS | 44,00 GB/s / 486,4 GFLOPS |
| CPU (Host) | Intel Core i5-1135G7 (8T) | AMD Ryzen 5 7520U (8T) |
 
- **Banda de memória:** as duas iGPUs usam a RAM do notebook e empatam na referência teórica (42,67 GB/s na Intel contra 44,00 GB/s na AMD).
- **Poder de cálculo:** a Intel tem cerca de 3,4× mais capacidade teórica (1664 contra 486,4 GFLOPS FP32; 80 EUs contra 2 CUs). O pico FP32 entra aqui apenas como referência da capacidade de cálculo das GPUs, não como medida de desempenho do Game of Life.
- **Múltiplo preferido:** 32 na Intel (sub-group) e 64 na AMD (wavefront). Isso explica por que `local = 32` subutiliza a AMD (Seção 6).
- **Memória local:** 64 KB por unidade de cômputo nas duas, relevante para a variante `__local`.
- **Drivers:** a Intel usa o runtime NEO. A AMD roda sobre o Mesa Rusticl, ativado com `RUSTICL_ENABLE=radeonsi`.
- **Adaptação do enunciado:** o enunciado prevê uma TITAN RTX com `nvidia-smi`. Aqui as verificações de ambiente foram trocadas pelas equivalentes de cada máquina (ICD, `clinfo`, telemetria via sysfs).
---
 
## 2. Parâmetros, compilação e validação (Seção 3.1)
 
| Verificação | Intel Iris Xe | AMD Radeon 610M |
|---|---|---|
| Grade / Iterações / Reps | 500×500 / 50.000 / 3 | 500×500 / 50.000 / 3 |
| Compilação (`gcc -O2 -g`) | OK (0 warnings) | OK (0 warnings) |
| Validação vs. C Serial | 20/20 PASS | 22/22 PASS |
 
- As duas máquinas usam exatamente os mesmos parâmetros (500 × 500, `ITER = 50000`, `REPS = 3`, local sizes 32 a 512). A comparação é, portanto, direta.
- A biblioteca (`-lOpenCL`) vem depois do fonte na linha de compilação, por causa do `--as-needed`.
- A validação compara a grade final inteira (não só a contagem de células vivas), em casos de tamanhos variados (64×64, 50×37, 7×5 e 500×500), para todos os local sizes. Os casos 50×37 e 7×5 testam grades não quadradas e menores que o work-group.
---
 
## 3. Baseline serial e medição de tempo (Seções 3.1.1 e 3.2)
 
| Métrica (média ± dp) | Intel Iris Xe | AMD Radeon 610M |
|---|---|---|
| T_serial médio (s) | 222,927 | 510,620 |
| T_setup (s) | 0,0250 ± 0,0024 | 0,0956 ± 0,0196 |
| T_kernel total (s) | 6,9580 ± 0,0550 | 37,7693 ± 0,5618 |
| T_total host (s) | 8,8957 ± 0,0592 | 52,2283 ± 0,9285 |
| `time -v` wall (s) | 8,843 ± 0,049 | 51,437 ± 0,194 |
| Max RSS OpenCL / Serial (MB) | 174,7 / 7,7 | 267,4 / 7,6 |
 
**Decomposição e classificação de custos**
 
| Componente de custo | Intel Iris Xe | AMD Radeon 610M |
|---|---|---|
| Setup (contexto/build) | 0,28% | 0,18% |
| Kernel (eventos) | **78,22%** | **72,32%** |
| Overhead lançamento/filas | 20,90% | 27,33% |
| Transferências (HtoD + DtoH) | 0,01% | 0,01% |
| Dominância computacional | Alta (kernel) | Alta (kernel) |
| Impacto de PCI Express | Desprezível (iGPU) | Desprezível (iGPU) |
| Custo de enfileiramento | Moderado/Alto | Alto |
| Classificação global | **Kernel-bound** | **Kernel-bound** |
 
![Decomposição de custos do T_total](graficos/01_decomposicao_custos.png)
 
**Análise**
 
- **Ganho sobre o serial:** na AMD, 510,62 s caem para 52,23 s (≈ 9,8× no total e ≈ 13,5× só no kernel, que leva 37,77 s). Na Intel, 222,93 s caem para 8,90 s (≈ 25×).
- **Classificação: kernel-bound.** O kernel consome 78,22% do tempo na Intel e 72,32% na AMD. O primeiro passo para acelerar é otimizar o kernel.
- **Transferências e setup:** HtoD + DtoH somam 0,01% do total e o setup no máximo 0,28%. Isso se explica porque a grade (1 MB) vai e volta uma única vez, e porque são iGPUs com memória compartilhada, sem barramento PCIe discreto. Aqui HtoD e DtoH medem cópia dentro da memória do sistema.
- **Overhead de lançamento/filas (T_laço − T_kernel):**
  - É o tempo entre o fim de um kernel e o início do próximo. Inclui o controle do laço `for` na CPU, a chamada `clEnqueueNDRangeKernel`, o empacotamento do comando pelo driver, a latência da fila e a sincronização.
  - São 100 002 lançamentos (2 kernels × 50 001 gerações). O acumulado é de 1,86 s (20,90%) na Intel e 14,28 s (27,33%) na AMD.
  - Dividindo pelo número de lançamentos, a lacuna média é de ≈ 19 µs por lançamento na Intel e ≈ 143 µs na AMD. Pequena em cada vez, mas multiplicada por 100 mil.
- **Estabilidade:** os desvios padrão são baixos (na AMD, ±0,56 s no kernel e ±0,93 s no total), então as 3 repetições são consistentes.
- **Oportunidade de otimização:** reduzir as chamadas de enfileiramento, por exemplo fundindo kernels ou trocando o `copy_back` por *ping-pong* de buffers (alternar os ponteiros no host). Isso cortaria os lançamentos de 100 002 para 50 001 e eliminaria metade do tráfego compulsório. Não foi implementado neste trabalho.
---
 
## 4. Medição externa com `/usr/bin/time -v` (Seção 3.2.3)
 
| Métrica (média ± dp) | Intel Iris Xe | AMD Radeon 610M |
|---|---|---|
| T_total host (s) | 8,835 ± 0,050 | 51,398 ± 0,194 |
| T_kernel eventos (s) | 6,911 ± 0,062 | 37,345 ± 0,120 |
| wall time `-v` (s) | 8,843 ± 0,049 | 51,437 ± 0,194 |
| user (s) | 0,500 ± 0,010 | 4,760 ± 0,150 |
| system (s) | 1,440 ± 0,050 | 5,950 ± 0,130 |
| Max RSS (MB) | 174,7 ± 0,0 | 267,4 ± 0,1 |
| wall − T_total (s) | 0,008 ± 0,001 | 0,038 ± 0,001 |
| Max RSS C serial (MB) | 7,7 | 7,6 |
 
- **Coerência das medições:** o wall time externo (8,84 s na Intel e 51,44 s na AMD) bate com o T_total interno (8,90 s e 52,23 s da Seção 3). A instrumentação em C não esconde custos relevantes.
- **Por que os valores diferem um pouco:** vêm de duas etapas independentes do script (`measure` e `time`), com 3 execuções cada. A variação de ≈ 1,5% na AMD está dentro da oscilação normal do sistema e do boost da APU.
- **`wall − T_total`:** 0,008 s (Intel) e 0,038 s (AMD) correspondem à carga do driver/ICD e ao encerramento do processo.
- **Memória do host (Max RSS):** o serial usa ≈ 7,6 MB, contra 174,7 MB (Intel) e 267,4 MB (AMD) no OpenCL. A diferença não vem da grade de 1 MB, e sim do runtime OpenCL, do compilador JIT do driver (na AMD, Rusticl + ACO) e dos 100 002 objetos `cl_event` usados para o profiling.
- **Tempo de CPU (user + system):** inclui as threads do runtime e a espera ativa do `clFinish`. Não representa tempo de GPU, que só é obtido pelos eventos OpenCL.
---
 
## 5. Variação do local size (Seção 3.3)
 
**Tabela 1 — Desempenho por local size (500×500; 50.001 gerações)**
 
| Local | Intel T_kern (s) | Intel T_tot (s) | Intel BW (GB/s) | AMD T_kern (s) | AMD T_tot (s) | AMD BW (GB/s) |
|---|---|---|---|---|---|---|
| 32 | 6,9631 ± 0,0217 | 8,9027 ± 0,0768 | 28,72 ± 0,09 | 37,5179 ± 0,0248 | **51,4553 ± 0,0519** | 5,33 ± 0,00 |
| 64 | **6,9057 ± 0,0195** | **8,8389 ± 0,0589** | **28,96 ± 0,08** | **37,4443 ± 0,0551** | 51,6124 ± 0,1097 | **5,34 ± 0,01** |
| 128 | 6,9562 ± 0,0549 | 8,8658 ± 0,0749 | 28,75 ± 0,23 | 37,8069 ± 0,2393 | 52,2813 ± 0,1599 | 5,29 ± 0,03 |
| 256 | 7,0069 ± 0,0534 | 8,9351 ± 0,0714 | 28,55 ± 0,22 | 37,7201 ± 0,4745 | 52,1333 ± 0,6604 | 5,30 ± 0,07 |
| 512 | 7,2181 ± 0,0239 | 9,1618 ± 0,0189 | 27,71 ± 0,09 | 37,5227 ± 0,2051 | 51,8152 ± 0,4376 | 5,33 ± 0,03 |
 
![T_kernel e T_total em função do local size](graficos/02_local_size_tempo.png)
 
- **Melhor ponto:** `local = 64` tem o menor T_kernel nas duas GPUs (6,91 s e 28,96 GB/s na Intel; 37,44 s e 5,34 GB/s na AMD).
- **A variação é pequena:**
  - AMD: de 32 a 512, o T_kernel varia menos de 1% (37,44 a 37,81 s). O menor T_total, em `local = 32` (51,46 s), é só uma oscilação de ≈ 0,16 s no overhead de fila.
  - Intel: entre 32 e 128 a diferença é menor que 1%, comparável ao desvio. Só `local = 512` destoa (+4,5% de T_kernel), provavelmente por ser o limite do dispositivo e gerar poucos grupos (489).
- **Relação com a ocupação:** a ocupação teórica da AMD dobra de `local = 32` para `64`, mas o tempo não muda (Seção 6). O gargalo não está na ocupação.
- **O T_total** varia pouco com o local size, porque a distância para o T_kernel (≈ 14 s na AMD) é overhead de fila, independente do tamanho do grupo.
---
 
## 6. Ocupação teórica (Seção 3.4)
 
**Tabela 2 — Ocupação teórica (kernel base, sem `__local`)**
 
| Local | Intel Ocup. (DSS) | Intel fator limitante | AMD Ocup. (CU) | AMD fator limitante |
|---|---|---|---|---|
| 32 | 100,0% | work-items/DSS | **50,0%** | work-groups/CU |
| 64 | 100,0% | work-items/DSS | 100,0% | work-items/CU, work-groups/CU |
| 128 | 100,0% | work-items/DSS | 100,0% | work-items/CU |
| 256 | 100,0% | work-items/DSS | 100,0% | work-items/CU |
| 512 | 100,0% | work-items/DSS | 100,0% | work-items/CU |
 
![Ocupação teórica por local size e tempos medidos](graficos/03_ocupacao_teorica.png)
 
**Fórmula usada**
 
```
Ocupação = work-items ativos por CU / máximo de work-items por CU
w_ativos = min( floor(W_max / L), G_max, floor(R_max / (r × L)), floor(M_max / m_local) )
work-items ativos = w_ativos × L
```
 
`L` é o local size, `W_max` os work-items máximos por unidade, `G_max` os work-groups máximos, `R_max` os registradores, `r` os registradores por work-item, `M_max` a memória local da unidade e `m_local` a memória local por grupo.
 
**Parâmetros por unidade de cômputo**
 
| | AMD (CU, RDNA 2) | Intel (DSS, Xe-LP) |
|---|---|---|
| Work-items residentes | 1024 | 3584 |
| Work-groups residentes | 16 | sem limite documentado |
| Registradores | 65 536 (kernel usa 24 por work-item) | GRF fixo por thread, não limita |
| Memória local | 65 536 B | 65 536 B |
 
**Resultados do kernel base**
 
- **Intel (80 EUs / 5 DSS, SIMD32):** 100% em todos os local sizes, sempre limitada por work-items/DSS.
- **AMD (2 CUs, wavefront 64):** 50% em `local = 32`, porque a CU aceita no máximo 16 grupos (16 × 32 = 512 de 1024 work-items), além de usar só metade do wavefront de 64. De `local = 64` em diante chega a 100%.
- Os registradores não limitam: 24 × 1024 = 24 576 de 65 536 (37,5%). O baseline não usa `__local`.
**Efeito do `__local`.** Na variante `gol_kernel_local.cl`, cada work-group aloca um tile de 12 312 B (`__local uint tile[3][1026]`). Com 65 536 B por unidade, cabem no máximo `floor(65536 / 12312) = 5` grupos por unidade.
 
| Local size | AMD: grupos ativos | AMD: ocupação com `__local` | Intel: ocupação com `__local` * |
|---|---|---|---|
| 32 | 5 | 15,6% | 4,5% |
| 64 | 5 | 31,3% | 8,9% |
| 128 | 5 | 62,5% | 17,9% |
| 256 | 4 | 100,0% | 35,7% |
| 512 | 2 | 100,0% | 71,4% |
 
\* Calculado com os mesmos parâmetros da tabela acima (5 grupos × local size ÷ 3584).
 
- **Trade-off clássico:** quanto mais memória local por grupo, menos grupos cabem ao mesmo tempo. Com local size pequeno, o limite de 5 grupos derruba a ocupação.
- **Nas otimizações (Seção 7) o local size é 256.** Nesse ponto a AMD continua em 100% mesmo com `__local`, então a ocupação **não** explica o mau desempenho do `__local` na AMD. Já a Intel cai para 35,7% e ainda assim vence com `__local`.
- **Ocupação alta não garante ganho.** Os gráficos de tempo mostram isso: a AMD dobra a ocupação e o tempo não se altera, porque o gargalo está em outro lugar (instruções caras dentro do kernel).
---
 
## 7. Otimizações de memória (Seção 3.5)
 
| Variante | Intel T_kernel (s) | Intel speedup | Intel BW (GB/s) | AMD T_kernel (s) | AMD speedup | AMD BW (GB/s) |
|---|---|---|---|---|---|---|
| baseline | 7,0445 ± 0,0369 | 1,00× | 28,39 | 37,5320 ± 0,3855 | 1,00× | 5,33 |
| coalescência | 4,8574 ± 0,0151 | 1,45× | 41,18 | 9,4491 ± 0,0049 | **3,97×** | 21,17 |
| `__local` (+ barrier) | 4,6034 ± 0,0484 | **1,53×** | 43,45 | 11,9737 ± 0,0016 | 3,13× | 16,70 |
| `__constant` | 5,3112 ± 0,0199 | 1,33× | 37,66 | 10,8158 ± 0,3595 | 3,47× | 18,51 |
 
![Speedup de kernel e banda efetiva por variante](graficos/04_otimizacoes_memoria.png)
 
GCUPS das variantes (12,50025 bilhões de atualizações ÷ T_kernel da tabela acima):
 
| Variante | Intel (GCUPS) | AMD (GCUPS) |
|---|---|---|
| baseline | 1,77 | 0,333 |
| coalescência | 2,57 | 1,32 |
| `__local` | 2,72 | 1,04 |
| `__constant` | 2,35 | 1,16 |
 
**O que muda na prática em cada variante**
 
| Variante | O que muda | Intel | AMD |
|---|---|---|---|
| Coalescência | Troca `%` por testes simples de borda (`?:`) e lê o centro uma vez | 1,45× | **3,97× (melhor)** |
| `__constant` | Guarda deslocamentos e regra em memória constante e remove `%` | 1,33× | 3,47× |
| `__local` | O grupo copia 3 faixas para memória rápida compartilhada (leituras 9 → ≈ 3) | **1,53× (melhor)** | 3,13× |
 
**Analogia.** Cada work-item é um funcionário que precisa olhar 8 células vizinhas para decidir se a sua vive ou morre. O baseline usa várias divisões inteiras (`%`) para tratar as bordas, uma operação lenta na GPU por falta de hardware dedicado (é como fazer uma conta longa a cada olhada).
 
**Explicação de cada variante**
 
1. **Coalescência (o nome engana).** O acesso do baseline já era contíguo, pois work-items adjacentes leem endereços adjacentes. O ganho vem de cortar a aritmética inteira (os módulos). Pesa muito na AMD (GPU pequena, 2 CUs: 3,97×) e menos na Intel, que já usava 67% da banda (1,45×).
2. **`__constant`.** É ideal para dados lidos no mesmo endereço por todos os work-items (os deslocamentos), mas não para a tabela da regra. O ganho vem da remoção dos módulos. Perde para a coalescência porque o laço executa mais instruções.
3. **`__local`.** É como o grupo copiar a página do livro uma vez e todos consultarem a cópia. Na Intel vence (1,53×, 5,5% sobre a coalescência). Na AMD é a pior das três (3,13×), pois a banda não era o limite e a barreira e o tile custam tempo.
**Análise de divergência (Seção 3.5.4).** A divergência de warp/wavefront fica restrita à guarda `gid < N` no último work-group e aos desvios curtos da regra B3/S23. Ela só custa caro quando os caminhos são longos e muitos work-items do mesmo grupo discordam, o que não ocorre aqui. Portanto, a divergência não explica o tempo de execução.
 
**Conclusão: gargalo por máquina**
 
| | Natureza do gargalo | Variante vencedora | Por quê |
|---|---|---|---|
| Intel | Limitada por memória | `__local` | Menos leituras globais |
| AMD | Limitada por cálculo | Coalescência | Menos instruções |
 
**Ressalvas**
 
- Sem Nsight e sem contadores de hardware, o gargalo não foi medido diretamente. A leitura acima é consistente com os números, mas é uma inferência.
- Na Intel, `__local` chega a 43,45 GB/s, ou 101,8% da referência de 42,67 GB/s. Isso mostra que o pico é uma estimativa e que o tráfego compulsório é um modelo, não uma medição no barramento.
- O baseline desta seção vem de uma execução separada da Seção 5 (local = 256), então há pequenas diferenças de tempo entre as duas (por exemplo, 7,04 s e 7,01 s na Intel).
---
 
## 8. Métricas de desempenho (Seção 3.6)
 
### 8.1 Largura de banda efetiva e GCUPS
 
**Por que não GFLOPS.** O Game of Life usa apenas operações inteiras e lógicas (somas e comparações de 0s e 1s), sem ponto flutuante. Medir GFLOPS não faz sentido direto. Na prática, o desempenho desse tipo de simulação é avaliado por:
 
- **CUPS / GCUPS (Cell Updates Per Second / Giga-CUPS):** quantos bilhões de células são atualizadas por segundo. É o equivalente direto dos GFLOPS para autômatos celulares.
- **Largura de banda de memória (GB/s):** cada célula exige poucas operações simples sobre 8 vizinhos, então o gargalo costuma ser ler e gravar na memória.
- **GFLOPS equivalentes (só como estimativa):** alguns benchmarks contam 9 a 10 operações por atualização de célula e convertem para GOPS para comparar com outros algoritmos. Esta análise não adota essa conversão, por depender de uma contagem arbitrária.
**Equações adotadas**
 
```
Atualizações totais    = 250 000 células × 50 001 gerações = 12 500 250 000
GCUPS                  = atualizações / T_kernel / 10^9
BW efetiva compulsória = (16 B × atualizações) / T_kernel = 200,0 GB / T_kernel
BW efetiva lógica      = (48 B × atualizações) / T_kernel = 600,0 GB / T_kernel
```
 
Os 16 B compulsórios são 8 B do `evolve` (1 leitura + 1 escrita) mais 8 B do `copy_back`. Os 48 B lógicos contam as 9 leituras da vizinhança. Por construção, **BW compulsória = 16 × GCUPS**, então as duas métricas têm o mesmo formato nos gráficos.
 
**Banda efetiva compulsória e % do pico, por local size**
 
| Local | Intel — BW comp. (GB/s \| % pico) | AMD — BW comp. (GB/s \| % pico) |
|---|---|---|
| 32 | 28,72 ± 0,09 (67,31%) | 5,33 ± 0,00 (12,12%) |
| **64** | **28,96 ± 0,08 (67,87%)** | **5,34 ± 0,01 (12,14%)** |
| 128 | 28,75 ± 0,23 (67,38%) | 5,29 ± 0,03 (12,02%) |
| 256 | 28,55 ± 0,22 (66,89%) | 5,30 ± 0,07 (12,05%) |
| 512 | 27,71 ± 0,09 (64,93%) | 5,33 ± 0,03 (12,11%) |
 
**GCUPS por local size** (calculado do T_kernel da Seção 5)
 
| Local | Intel (GCUPS) | AMD (GCUPS) |
|---|---|---|
| 32 | 1,795 | 0,333 |
| **64** | **1,810** | **0,334** |
| 128 | 1,797 | 0,331 |
| 256 | 1,784 | 0,331 |
| 512 | 1,732 | 0,333 |
 
![Largura de banda efetiva e GCUPS por local size](graficos/05_metricas_bw_gcups.png)
 
**Análise (local = 64)**
 
- **Picos de referência:** Intel 42,67 GB/s e 1664 GFLOPS (FP32); AMD 44,00 GB/s e 486,4 GFLOPS (FP32).
- **Intel:** 28,96 GB/s, ou 67,87% da referência (1,81 GCUPS).
- **AMD:** 5,34 GB/s, ou 12,14% da referência (0,334 GCUPS).
- **Distância entre promessa e entrega:** os picos de memória são quase iguais, mas a Intel chega perto do teto e a AMD fica bem abaixo. Como o local size quase não altera as curvas, o fator decisivo é outro.
- **Por que a AMD aproveita tão pouco:** o baseline executa 18 módulos inteiros por célula (2 por vizinho × 9 posições). Com apenas 2 CUs, a AMD fica presa no cálculo antes de saturar a LPDDR5. A Intel, com 80 EUs, absorve melhor esse custo. A evidência é a coalescência, que remove o `%` e leva a AMD de 12% para 48% da referência de banda (21,17 GB/s). Isto é uma inferência, não uma medição direta do gargalo.
- **Banda lógica:** na Intel chega a ≈ 87 GB/s (≈ 203% da referência), porque o cache absorve as leituras repetidas da vizinhança. Esse valor mede a taxa de acessos pedidos, não tráfego real na memória.
- **Perfil memory-bound:** o algoritmo faz poucas contas por byte movido. Por isso a banda, e não o cálculo, é a métrica natural de eficiência.
### 8.2 Speedup total e speedup de kernel
 
**Speedup por local size — total, kernel e sem setup**
 
| Local | Intel total | Intel kernel | Intel sem setup | AMD total | AMD kernel | AMD sem setup |
|---|---|---|---|---|---|---|
| 32 | 25,04× | 32,02× | 25,12× | 9,92× | 13,61× | 9,95× |
| **64** | **25,22×** | **32,28×** | **25,29×** | **9,89×** | **13,64×** | **9,92×** |
| 128 | 25,14× | 32,05× | 25,23× | 9,77× | 13,51× | 9,78× |
| 256 | 24,95× | 31,82× | 25,03× | 9,79× | 13,54× | 9,82× |
| 512 | 24,33× | 30,88× | 24,41× | 9,85× | 13,61× | 9,87× |
 
**Cálculos** (500×500; 50.001 gerações)
 
```
Speedup        = T_serial / T_total_opencl
Speedup_kernel = T_serial / T_kernel
Baselines: Intel T_serial = 222,927 s | AMD T_serial = 510,620 s
```
 
| Máquina | Métrica | Fórmula aplicada | Resultado | Diferença (kernel → total) |
|---|---|---|---|---|
| Intel (local = 64) | Speedup | 222,927 / 8,8389 | 25,22× | −7,06× (−21,9%) |
| Intel (local = 64) | Speedup_kernel | 222,927 / 6,9057 | 32,28× | — |
| Intel (local = 256) | Speedup | 222,927 / 8,9351 | 24,95× | −6,87× (−21,6%) |
| Intel (local = 256) | Speedup_kernel | 222,927 / 7,0069 | 31,82× | — |
| AMD (local = 64) | Speedup | 510,620 / 51,6124 | 9,89× | −3,75× (−27,5%) |
| AMD (local = 64) | Speedup_kernel | 510,620 / 37,4443 | 13,64× | — |
| AMD (local = 256) | Speedup | 510,620 / 52,1333 | 9,79× | −3,75× (−27,7%) |
| AMD (local = 256) | Speedup_kernel | 510,620 / 37,7201 | 13,54× | — |
 
![Speedup total vs. speedup de kernel por local size](graficos/06_speedup_local_size.png)
 
- **O que cada um mede:** o Speedup_kernel isola a execução efetiva na GPU (`CL_PROFILING_COMMAND_END − START`) e representa o teto teórico. O Speedup reflete o ganho ponta a ponta percebido pelo usuário.
- **De onde vem a diferença:** a queda de ≈ 21,9% (Intel) e ≈ 27,5% (AMD) vem do overhead de enfileiramento (≈ 100 mil chamadas de `evolve` + `copy_back`). Transferências (≤ 0,01%) e setup (≤ 0,28%) são irrisórios, e por isso o Speedup "sem setup" fica quase idêntico ao total.
- **O Speedup_kernel não elimina o overhead:** ele simplesmente não o contabiliza, pela forma como o T_kernel é medido (soma dos intervalos START–END de cada kernel, sem as lacunas entre eles).
---
 
## 9. Comparação com trabalhos anteriores e crossover (Seção 3.7)
 
### 9.1 Tabela comparativa
 
| Versão | Grade × Iterações | Wall-clock (s) | Speedup vs. C serial |
|---|---|---|---|
| AMD — C serial (Trabalho 2) | 500×500 × 5.000 | 49,44 | 1,00× |
| AMD — OpenMP, 4 threads (Trabalho 2) | 500×500 × 5.000 | 13,15 | 3,76× |
| Intel — C serial (Trabalho 2) | 500×500 × 5.000 | 22,10 | 1,00× |
| Intel — OpenMP, 4 threads (Trabalho 2) | 500×500 × 5.000 | 7,90 | 2,80× |
| Cluster (i3-3240) — Serial MPI (Trabalho 3) | 500×500 × 50.000 | 409,64 | 1,00× |
| Cluster (i3-3240) — MPI Base, 4 nós (Trabalho 3) | 500×500 × 50.000 | 119,80 | 3,42× |
| AMD — C serial (Trabalho 4) | 500×500 × 50.000 | 510,62 | 1,00× |
| AMD — OpenCL baseline (Trabalho 4) | 500×500 × 50.000 | 51,84 (total) / 37,53 (kernel) | 9,85× / 13,60× |
| AMD — OpenCL coalescência (Trabalho 4) | 500×500 × 50.000 | 20,50 (total) / 9,45 (kernel) | 24,90× / 54,04× |
| Intel — C serial (Trabalho 4) | 500×500 × 50.000 | 222,93 | 1,00× |
| Intel — OpenCL baseline (Trabalho 4) | 500×500 × 50.000 | 8,99 (total) / 7,04 (kernel) | 24,80× / 31,65× |
| Intel — OpenCL `__local` (Trabalho 4) | 500×500 × 50.000 | 6,55 (total) / 4,60 (kernel) | 34,04× / 48,43× |
 
![Comparação com trabalhos anteriores: CPU (OpenMP/MPI) vs. GPU (OpenCL)](graficos/07_trabalhos_anteriores.png)
 
**Cuidado metodológico: as cargas não são iguais.**
 
- O Trabalho 2 (OpenMP) usou **5 000** iterações. Os Trabalhos 3 (MPI) e 4 (OpenCL) usaram **50 000**.
- Por isso, cada speedup é calculado em relação ao C serial da própria máquina e da mesma carga. Dividir o tempo do OpenMP (5 000 iterações) pelo serial de 50 000 iterações inflaria o resultado (daria 28,22× na Intel, quando o valor correto é 2,80×).
- O baseline OpenCL desta tabela vem da execução das otimizações (Seção 7), por isso difere um pouco do baseline da Seção 3 (por exemplo, 9,85× contra 9,89× na AMD).
- O MPI rodou em um cluster de 4 nós (i3-3240), com serial local de 409,64 s. Os 119,8 s equivalem a **3,42×** (85,5% de eficiência), limitado pela comunicação via rede a cada geração.
**Resultados (50 000 gerações, OpenCL otimizado)**
 
| | OpenMP (4 threads) | OpenCL total | OpenCL só kernel | Mais rápido que o MPI (4 nós) |
|---|---|---|---|---|
| Intel | 2,80× | 34,04× (`__local`) | 48,43× | 18,3× |
| AMD | 3,76× | 24,90× (coalescência) | 54,04× | 5,8× |
 
A comparação com o MPI usa tempos absolutos de máquinas diferentes, então é indicativa.
 
### 9.2 Crossover point
 
| Ponto de crossover (100 gerações, local = 256) | Intel Iris Xe | AMD Radeon 610M |
|---|---|---|
| Crossover (T_total, com setup) | N = 128 | N = 256 |
| Crossover (sem setup fixo) | N = 64 | N = 128 |
 
| N | Intel — speedup | AMD — speedup |
|---|---|---|
| 32 | 0,07× (CPU) | 0,06× (CPU) |
| 64 | 0,27× (CPU) | 0,16× (CPU) |
| 128 | 1,53× (GPU) | 0,59× (CPU) |
| 256 | 4,57× (GPU) | 1,73× (GPU) |
| 512 | 11,34× (GPU) | 5,51× (GPU) |
| 1024 | 20,98× (GPU) | 9,26× (GPU) |
| 2048 | 23,20× (GPU) | 11,78× (GPU) |
| 4096 | 22,92× (GPU) | 12,89× (GPU) |
 
![Crossover point: speedup da GPU em função de N](graficos/08_crossover_point.png)
 
- **Para N pequeno a CPU vence:** o custo fixo de setup (plataforma, contexto, compilação do kernel, buffers) e de lançamento supera o tempo de computação.
- **Intel:** cruza em N = 128 com setup (N = 64 sem setup) e chega a 22,92× em N = 4096.
- **AMD:** cruza em N = 256 com setup (N = 128 sem setup) e chega a 12,89× em N = 4096.
- **Por que a AMD cruza mais tarde:** o setup dela é maior (≈ 0,096 s contra ≈ 0,025 s na Intel no problema base), o que domina o T_total nas grades pequenas.
- **Quando a GPU compensa:** em algoritmos embaraçosamente paralelos e limitados por banda, com muito trabalho por lançamento. Perde em entradas pequenas e em algoritmos com dependências seriais longas ou pouca paralelização. Aqui a dependência entre gerações é resolvida por lançamentos sequenciais, e é isso que gera o overhead de fila.
---
 
## 10. Monitoramento da GPU (Seção 3.8)
 
| Métrica de telemetria | Intel Iris Xe | AMD Radeon 610M |
|---|---|---|
| Utilização média da GPU (%) | n/d | 91,4% |
| Potência GPU/uncore média / máx. (W) | 2,79 / 8,26 | n/d |
| Potência pacote CPU+iGPU média / máx. (W) | 8,71 / 16,34 | 8,73 / 22,39 |
| Clock gráfico real/sclk médio / máx. (MHz) | 0 / 0 | 1837 / 1900 |
| Clock gráfico solicitado médio / máx. (MHz) | 1267 / 1267 | n/d |
| Clock gráfico máximo do dispositivo (MHz) | 1300 | 1899 |
| Clock de memória médio / máx. (MHz) | n/d | 694 / 800 |
| Temperatura máxima (°C) | 75,0 | 62,0 |
 
![Telemetria e monitoramento da GPU](graficos/09_monitoramento_gpu.png)
 
**AMD Radeon 610M (amdgpu sysfs)**
 
- Utilização média de 91,4% (155 de 164 amostras com GPU ativa).
- Clock médio de 1837 MHz e máximo de 1900 MHz, contra 1899 MHz do dispositivo: atingiu o boost.
- Temperatura máxima de 62,0 °C. Potência média de 8,73 W e pico de 22,39 W.
**Intel Iris Xe (sysfs / fdinfo / RAPL)**
 
- Potência do pacote (CPU + iGPU) de 8,71 W em média e 16,34 W no máximo; gráficos (uncore) com 2,79 W e 8,26 W.
- Temperatura máxima de 75,0 °C. Clock solicitado de 1267 MHz, contra 1300 MHz de máximo.
- Utilização e memória via fdinfo ficaram `n/d`, e o clock real (`act_freq`) registrou 0 MHz. Isso indica falha de leitura, não GPU parada, portanto **a conclusão sobre boost da Intel é inconclusiva**. Foram apenas 3 intervalos de amostragem.
**Cuidado ao comparar potência.** Os valores de potência das duas máquinas vêm de fontes diferentes (RAPL na Intel, `hwmon` do `amdgpu` na AMD). Em APUs, o `hwmon` da AMD provavelmente reporta a potência do chip inteiro, então a comparação mais justa é com a potência de pacote da Intel (8,71 / 16,34 W), e não com o uncore (2,79 / 8,26 W).
 
**Limitação:** o Nsight Compute não suporta OpenCL, e não foram usados contadores de hardware equivalentes nas GPUs deste trabalho. O profiling se apoia em eventos OpenCL, `clinfo` e telemetria via sysfs.
 
---
 
## 11. Conclusões e limitações
 
**Conclusões**
 
1. **O baseline é kernel-bound e o local size não o altera.** O ganho só aparece ao atacar o custo dentro do kernel.
2. **O gargalo depende da máquina.** A Intel é limitada por memória (vence `__local`). A AMD é limitada por cálculo (vence a coalescência, que corta aritmética inteira).
3. **O overhead de lançamento (≈ 100 mil kernels) é o segundo maior custo** e é o que separa o speedup total do speedup de kernel.
4. **A GPU compensa a partir de grades pequenas** (N = 128 na Intel e N = 256 na AMD) e supera OpenMP e MPI na carga completa.
**Limitações**
 
- Os picos de banda e de FP32 são estimados a partir das especificações, e os 200 GB de tráfego compulsório são um modelo. Os percentuais são indicativos.
- O serial foi medido uma única vez por máquina (`SERIAL_REPS = 1`), então não há desvio padrão para ele.
- Sem contadores de hardware, as explicações de gargalo são inferências coerentes com os dados.
- Os drivers (NEO e Rusticl) são diferentes, então parte da diferença entre as GPUs pode vir do compilador e do runtime, não só do hardware.
- Os valores de OpenMP e MPI vêm de trabalhos anteriores, com cargas e máquinas distintas (Seção 9.1).
---
