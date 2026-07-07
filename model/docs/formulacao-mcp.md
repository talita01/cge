# Formulacao do EGC como MCP em Python (blueprint)

Destilacao da biblioteca de referencia da pasta `../` (Rutherford 1998/1999,
notas de MCP, dynamics 2004, PAEG/Gurgel) para guiar a implementacao em Python
puro. Cada bloco cita a fonte. O que as fontes NAO cobrem esta marcado como
LACUNA, com a estrategia para preencher. Nada aqui e inventado: formula sem
fonte e sinalizada.

Convencao: barra = valor de referencia/benchmark (p̄, x̄, C̄). sigma =
elasticidade de substituicao; rho = (sigma-1)/sigma. theta = share de valor de
referencia. pi = preco de usuario (bruto de imposto).

---

## 1. Forma de share calibrado (functions.py)

Fonte: Rutherford 1998 (mpsge.pdf), p. 91-96; Rutherford 1999, p. 4, 21.
As formulas abaixo foram conferidas pelo leitor contra as imagens das paginas.

### CES de nivel unico, n insumos
Custo de referencia e shares:
    C̄ = sum_i pī_i x̄_i ;  theta_i = pī_i x̄_i / C̄  (sum theta_i = 1)

Custo unitario:
    C(pi) = C̄ * [ sum_i theta_i (pi_i/pī_i)^(1-sigma) ]^(1/(1-sigma))

Demanda compensada (Shephard), para atividade de nivel y:
    x_i(pi, y) = x̄_i * (y/ȳ) * ( C(pi)/C̄ * pī_i/pi_i )^sigma

No benchmark (pi=pī, y=ȳ): C=C̄ e x_i=x̄_i. Replicacao por construcao.

### Casos especiais (implementar como ramos separados, nunca via formula geral)
- Cobb-Douglas, sigma=1:  C(pi) = C̄ * prod_i (pi_i/pī_i)^theta_i ;
  x_i = x̄_i (y/ȳ)(C/C̄)(pī_i/pi_i). Shares de gasto fixos. (Rutherford 1999, p.4)
- Leontief, sigma=0:  C(pi) = sum_i x̄_i pi_i ;  x_i = x̄_i (y/ȳ) (fixo).

### Lado do consumo (utilidade CES / demanda final)
Dispendio unitario e(p) com a mesma forma do custo CES; demanda Marshalliana:
    V = M / e(p)   (renda real)
    x_i = x̄_i * V * ( e(p) pī_i / p_i )^sigma
Efeito-renda por V, efeito-substituicao por (e*p̄/p)^sigma. (mpsge.pdf p.92;
Rutherford 1999 p.21: e_h(p) = [sum_i beta_ih p_i^(1-sigma_h)]^(1/(1-sigma_h)).)

### Aninhamento (NNCES de 2+ niveis)
Fonte: mpsge.pdf p.95-96. Para nest k com share omega_k e elasticidade sigma^k,
topo com elasticidade gamma:
    p_k(pi) = [ (sum_i s_ik theta_i (pi_i/pī_i)^(1-sigma^k)) / omega_k ]^(1/(1-sigma^k))
    C(pi)   = C̄ [ sum_k omega_k p_k(pi)^(1-gamma) ]^(1/(1-gamma))
    x_i(pi) = x̄_i sum_k ( C/C̄ * 1/p_k )^gamma * ( p_k pī_i / pi_i )^sigma^k
Niveis adicionais por recursao (cada agregado e "insumo" do nivel acima).
Implementar a arvore como estrutura de nodos {elasticidade, filhos, share}.

### LACUNA 1: CET com elasticidade finita
A forma de share calibrado da CET NAO consta de Rutherford 1998/1999 (so o caso
linear e o default sigma=0). O PAEG usa CET (etrae) para alocar terra/recursos
entre setores (Gurgel TP1, eq.19). Estrategia: derivar por simetria com a CES
(receita unitaria R(p)=R̄[sum_o theta_o (p_o/p̄_o)^(1+tau)]^(1/(1+tau)), oferta
por Shephard), marcar no codigo como derivada nao citada, e validar por
replicacao do benchmark. So entra na extensao multirregional/fatores especificos.

---

## 2. As tres condicoes do equilibrio como MCP (model.py)

Fonte: Rutherford 1999 p.3-5; Gurgel TP1 eqs.3-15; notas de MCP p.2-8.
Variaveis nao negativas: y (atividades), p (precos), M (rendas). Empilhar
z=(y,p,M) e montar F(z) com complementaridade 0 <= F(z) perp z >= 0.

(a) Lucro zero  perp  atividade y_j:
    F_y = C_j(p) - R_j(p) >= 0    (custo unitario - receita unitaria)
(b) Equilibrio de mercado  perp  preco p_i:
    F_p = sum_j y_j dPi_j/dp_i + dotacoes - demanda >= 0  (oferta liquida - demanda)
    (a oferta liquida vem de Shephard: dPi/dp_i = output liquido por unidade)
(c) Balanco de renda  perp  renda M_h:
    F_M = M_h - sum_i p_i omega_ih - receita_tributaria_h = 0

Folga complementar NAO e imposta; emerge da solucao. No benchmark, F(1) ~ 0.
Manter mapa EXPLICITO indice-de-variavel -> componente-de-F (nao confiar em
ordem; notas de MCP p.13).

Definicao formal do MCP (notas p.2): dado F e limites l<=z<=u, achar z,w,v com
F(z)-w+v=0, w,v>=0, w^T(z-l)=0, v^T(u-z)=0. Casos por variavel:
- livre (l=-inf,u=+inf): F_i=0
- l=0, u=+inf (tipico de y,p,M):  z_i>=0, F_i>=0, z_i F_i=0
- fixa (l=u): z_i preso, F_i livre (numerario).

---

## 3. Impostos ad-valorem (entram em functions.py via preco de usuario)

Fonte: Rutherford 1999 p.12-13, Apendice D; notas de MCP p.8.
- Imposto sobre INPUT e liquido: preco de usuario = p(1+t). Encarece o insumo.
- Imposto sobre OUTPUT e bruto: valor de usuario = p(1-t). Reduz o valor.
O multiplicador (1+t)/(1-t) entra no vetor pi ANTES de avaliar C(pi), p_k, demandas.
Receita tributaria do agente coletor: sum_j y_j (dPi_j/dpi) * (parcela do imposto),
soma no balanco de renda (b). Impostos NAO incidem em $DEMAND; tributar a montante.
Aliquota e preco de referencia de benchmark: t_fs = T_fs/FD_fs ; p̄ = 1+t_fs.

---

## 4. Numerario, Walras, normalizacao (solve.py)

Fonte: mpsge.pdf p.10, p.51; Rutherford 1999 p.4.
- Modelo determina so precos RELATIVOS (homogeneo grau 0). Um grau de liberdade.
- Lei de Walras: uma condicao de mercado e redundante. Fixar um numerario
  (um preco ou uma renda), remover/redundar a equacao correspondente.
- Robustez: manter cotas inferiores estritas nos precos (ex. p>=1e-6); funcoes
  CES com expoente negativo explodem em p=0 (notas de MCP p.9, P.LO=0.001).

---

## 5. Calibracao a partir da SAM (calibrate.py + dataprep.py)

Fonte: Rutherford 1999 p.6-13; Gurgel TP4 p.9-11.
SAM retangular com sinais: oferta/recebimento +, demanda/pagamento -.
Balanceada quando soma de cada LINHA = 0 (mercado) E cada COLUNA = 0 (zero-lucro /
renda). Precos de referencia = 1 => celulas da SAM SAO valores; x̄_i = celula;
theta_i = celula / soma-da-coluna. Elasticidades sao parametros livres (nao saem
da SAM): vem da tabela GTAP ja em parameters.py.

Estrutura de aninhamento do PAEG (Gurgel TP1 eq.16-20), a reproduzir:
- Producao Y: topo Leontief {valor adicionado, intermediarios};
  VA = CES(K, L) com esubva; cada intermediario = Armington CES(dom, imp) com esubd.
- Importacao M: CES sobre origens com esubm (Armington nivel 2). [multirregional]
- Consumo privado C: Cobb-Douglas sobre bens compostos (cada um Armington esubd).
- Governo G: Leontief sobre bens compostos.
- Fatores especificos (terra/RN): CET com etrae. [extensao]

Fechamento (Gurgel TP1 p.11): oferta de fator fixa; pleno emprego (preco flexivel);
investimento e saldo externo fixos; cambio real ajusta; numerario fixo.

### Teste de replicacao do benchmark (o criterio central de corretude)
Equivalente ao ITERLIM=0 do GAMS (Rutherford 1999 p.11-12; dynamics p.7):
resolver com z inicial = ponto de referencia; o residuo F(z_ref) deve ser ~0
(tolerancia ~1e-6). Se nao for, a calibracao ou as equacoes estao erradas.
Assertions de consistencia: x̄_output = soma dos x̄_inputs por coluna.

---

## 6. Dinamica (dynamics.py)

Fonte: dynamics.pdf (Rutherford 2004). ATENCAO: o texto cobre SO o modelo de
Ramsey forward-looking (previsao perfeita). O termo recursive-dynamic NAO aparece.

Transferivel tal e qual (independe das expectativas):
- Acumulacao: K_{t+1} = (1-delta) K_t + I_t.
- Calibracao do estoque inicial:  K̄0 = VK/(r+delta) ;  Ī = K̄0 (g+delta) ;
  p̄_K = 1+r ;  r̄_K = r+delta. (dynamics p.5-6)
- Alerta de consistencia: I, VK, g, r, delta nao fecham para valores
  arbitrarios; ajustar uma quantidade para o ano-base ser ponto da trajetoria.

### LACUNA 2: recursivo-dinamico com TFP endogena mirando PIB exogeno
O mecanismo do nosso modelo de origem (resolver periodo a periodo, atualizar K
num loop externo, TFP endogena gprod mirando trajetoria de rgdp exogena) NAO esta
em dynamics.pdf. A FONTE para isso e o proprio codigo GAMS do modelo
(FGV-SC-Energia/03_model: core_dyn.gms, pre_sim.gms, scenario_config.gms), ja
lido: restricao rgdp(r) >= rgdp_0(r) com TFP gprod complementar, rgdp_0 =
rgdp_init * gdp_g(t). Implementar a partir do GAMS, nao da biblioteca.
Referencias externas possiveis se preciso aprofundar: Dixon-Rimmer (MONASH),
familia TERM-Brasil/EFES. Nao consultadas ainda.

---

## 7. Solucao numerica (solve.py)

LACUNA 3: nenhuma fonte da pasta da o algoritmo numerico. As notas de MCP so
nomeiam PATH/MILES (Newton + line/path search, convergencia quadratica local,
sem garantia global). Plano (conhecimento padrao de complementaridade, a citar
Ferris-Pang / Dirkse-Ferris / Facchinei-Pang na implementacao, nao na pasta):
- Reformular o NCP via funcao de Fischer-Burmeister: phi(a,b)=a+b-sqrt(a^2+b^2),
  phi(a,b)=0 <=> a>=0,b>=0,ab=0. Sistema Phi(z)=0 resolvido por Newton semismooth.
- Jacobiano exato (preferir diferenciacao automatica/simbolica a diferencas
  finitas; Bussieck-Meeraus valorizam derivada exata).
- Continuacao/homotopia para choques grandes: tecnica importada do multi-step do
  GEMPACK (Harrison-Pearson 1996, 4.2-4.3). Parametrizar o choque por t in [0,1],
  resolver sequencia com warm start; passo adaptativo (nº de iteracoes de Newton
  como sinal). Extrapolacao de Richardson so como verificacao de qualidade.
- Escala: manter variaveis perto de 1; cotas inferiores estritas nos precos.

### Testes de unidade do solver (das notas de MCP p.5-12)
- Transporte Hitchcock-Koopmans como LCP (dados completos nas notas): comparar
  fluxos e precos com a solucao do LP primal-dual. Teste linear, com gabarito.
- Transporte isoelastico (NCP) com verificacao cruzada por NLP integravel
  (atencao a errata dos coeficientes na ultima pagina das notas).
- Transporte com imposto ad-valorem (NCP nao integravel): so testa convergencia.

---

## 8. Arquitetura de codigo (licoes de GAMS, agente 5)

Fonte: Bussieck-Meeraus cap.8; Zenios cap.10; Kendrick-Amman 1999.
- Separar em camadas: DADOS / MODELO / RELATORIO, com interfaces estaveis. O
  modulo de equacoes nao referencia o solver.
- Orientacao a conjuntos com eixos NOMEADOS (preferir dict indexado por tuplas
  ou xarray a arrays NumPy posicionais): da checagem de dominio de graca.
- Esparsidade: definir equacoes so sobre pares de indices existentes; jacobiano
  em scipy.sparse.
- Manter mapa rotulo<->indice plano (o solver opera em vetores planos).

---

## Ordem de implementacao sugerida

1. functions.py: CES/CD/Leontief calibrado + NNCES + testes (replicacao em
   pi=pī, homogeneidade, consistencia de Shephard). Nao precisa de dados.
2. solve.py: Newton + Fischer-Burmeister + homotopia + os 3 testes de transporte
   de Rutherford (com gabarito). Nao precisa de dados do Brasil.
3. dataprep.py: SAM de benchmark a partir do MBRA-FGV (IBGE/POF/renda).
4. calibrate.py + model.py: montar F(z), calibrar, passar no teste de replicacao.
5. scenarios.py, report.py, dynamics.py.
