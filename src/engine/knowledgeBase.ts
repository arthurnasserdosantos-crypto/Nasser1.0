export interface ExtendedKnowledgeTopic {
  id: string;
  keywords: string[];
  samplePhrases: string[];
  respond: (query: string, normQuery: string, isDeepOrVerbose: boolean) => string;
}

function normSimple(s: string): string {
  return s
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .trim();
}

export const EXTENDED_KNOWLEDGE_TOPICS: ExtendedKnowledgeTopic[] = [
  {
    id: 'tokens_embeddings',
    keywords: [
      'token',
      'tokens',
      'tokenizacao',
      'bpe',
      'embedding',
      'embeddings',
      'vetores',
      'janela de contexto',
      'subpalavras',
      'o que e token',
      'o que sao tokens'
    ],
    samplePhrases: [
      'o que são tokens em ia',
      'como funciona a tokenização',
      'o que são embeddings',
      'como funcionam os tokens no transformer'
    ],
    respond: (_q, nq, verbose) => {
      if (nq.includes('embedding') || nq.includes('vetor')) {
        return `**Embeddings** são representações numéricas (vetores densos, como arrays de 8.192 dimensões no Nasser 1.0) que traduzem palavras, frases ou conceitos para coordenadas matemáticas.\n\n- **Proximidade semântica:** Conceitos parecidos (ex.: *"rei"* e *"rainha"*, *"cachorro"* e *"gato"*) ficam próximos no espaço vetorial.\n- **Uso prático:** Permitem busca semântica, memória persistente entre conversas, recomendações e mecanismos de atenção (*Self-Attention*).${
          verbose
            ? `\n\n### Como o Transformer opera com Embeddings\n1. **Projeção Inicial:** Cada ID de token passa por uma tabela de lookup \`[vocabSize × d_model]\` para virar um vetor contínuo.\n2. **Codificação Posicional (RoPE):** *Rotary Position Embeddings* aplicam rotações trigonométricas nos vetores de Query e Key para codificar distâncias relativas ao longo da janela de 128K tokens.\n3. **Espaço Latente Contextual:** Ao atravessar as 98 camadas, o vetor deixa de representar só a palavra isolada e passa a carregar o sentido inteiro da frase.`
            : ''
        }`;
      }
      return `Na arquitetura de um Transformer, **tokens** são as unidades básicas em que o texto é fatiado antes de entrar na rede neural — não são exatamente palavras inteiras, mas pedaços frequentes (*subwords*, sílabas, símbolos ou espaços).\n\n- **Regra prática:** Em português e inglês, **100 tokens equivalem a cerca de 70–75 palavras** (ou 1 token ≈ 4 caracteres em média).\n- **Por que usar tokens (BPE)?** Permite lidar com qualquer palavra nova, código-fonte, emojis e múltiplos idiomas com um vocabulário fixo e eficiente (no Nasser 1.0 são **131.072 tokens** no vocabulário e **128K tokens** de janela).${
        verbose
          ? `\n\n### Ciclo completo de um Token nas 98 camadas\n1. **Segmentação (Byte-Pair Encoding):** O texto bruto vira uma sequência de IDs inteiros.\n2. **Atenção Causal (GQA 64Q / 8KV):** Cada token novo olha para todos os tokens anteriores relevantes na janela de 131.072 tokens para resolver pronomes, contexto e intenção.\n3. **Camadas Feed-Forward (SwiGLU):** Recuperam associações factuais e raciocínio aprendidos nos 100B parâmetros.\n4. **Cabeça de Saída (Softmax):** Calcula a distribuição de probabilidade para escolher o próximo token da resposta, um a um, até finalizar o pensamento.`
          : ''
      }`;
    }
  },
  {
    id: 'cloud_devops',
    keywords: [
      'cloud',
      'nuvem',
      'google cloud',
      'gcp',
      'aws',
      'azure',
      'kubernetes',
      'k8s',
      'ci/cd',
      'cicd',
      'microservicos',
      'serverless',
      'cloud run',
      'redis',
      'kafka',
      'devops',
      'deploy',
      'producao'
    ],
    samplePhrases: [
      'como funciona a computação em nuvem',
      'o que é kubernetes',
      'diferença entre monolito e microsserviços',
      'o que é ci cd',
      'como funciona o deploy em nuvem'
    ],
    respond: (_q, nq, verbose) => {
      if (nq.includes('kubernetes') || nq.includes('k8s')) {
        return `**Kubernetes (K8s)** é um orquestrador de contêineres que automatiza implantação, escalonamento automático (*autoscaling*), balanceamento de carga e recuperação de falhas (*self-healing*) em clusters de servidores.`;
      }
      if (nq.includes('microserv')) {
        return `**Monolito vs. Microsserviços:**\n\n- **Monolito:** Todo o sistema em uma única base implantável — mais simples, rápido para começar e fácil de depurar.\n- **Microsserviços:** Serviços independentes comunicando via HTTP/gRPC ou filas — útil quando times grandes precisam escalar módulos isolados, mas adiciona latência de rede e complexidade operacional.`;
      }
      if (nq.includes('ci/cd') || nq.includes('cicd')) {
        return `**CI/CD** significa **Integração Contínua** (rodar lint, testes e build automaticamente a cada commit) e **Entrega/Implantação Contínua** (publicar novas versões em ambiente de produção de forma segura e automatizada).`;
      }
      return `A **computação em nuvem** (Google Cloud, AWS, Azure) permite rodar servidores, bancos de dados, GPUs/TPUs e APIs sob demanda sem comprar hardware físico.\n\n- **IaaS / Containers (Cloud Run, Kubernetes):** Você empacota o serviço e a nuvem escala conforme o tráfego.\n- **Cache & Filas (Redis, Pub/Sub, Kafka):** Mantêm respostas rápidas e desacoplam tarefas pesadas.\n- **Escalabilidade:** Paga apenas pelo uso e suporta picos globais com baixa latência.${
        verbose
          ? `\n\n### Boas práticas para serviços em produção\n1. **Stateless por padrão:** Guardar estado em banco/cache externo (não em memória local efêmera ou cookies de sessão).\n2. **Health checks & Graceful Shutdown:** Permitir encerramento limpo sem derrubar requisições em andamento.\n3. **Observabilidade:** Métricas de latência (p95/p99), logs estruturados e limites de taxa (*rate limiting*).`
          : ''
      }`;
    }
  },
  {
    id: 'networking_security',
    keywords: [
      'internet',
      'http',
      'https',
      'dns',
      'tcp',
      'ip',
      'wifi',
      'vpn',
      'cors',
      'jwt',
      'oauth',
      'bearer',
      'sha256',
      'hash',
      'ssl',
      'tls',
      'firewall',
      'ddos',
      'xss',
      'sql injection',
      'ciberseguranca'
    ],
    samplePhrases: [
      'como funciona a internet',
      'o que é dns',
      'diferença entre http e https',
      'como funciona jwt e bearer token',
      'o que é cors'
    ],
    respond: (_q, nq, verbose) => {
      if (nq.includes('cors')) {
        return `**CORS (*Cross-Origin Resource Sharing*)** é um mecanismo de segurança dos navegadores que controla se um site em um domínio (\`siteA.com\`) pode ler respostas de uma API em outro domínio (\`api.siteB.com\`), validado pelos cabeçalhos \`Access-Control-Allow-*\` e requisições preflight \`OPTIONS\`.`;
      }
      if (nq.includes('dns')) {
        return `O **DNS (*Domain Name System*)** funciona como a lista telefônica da internet: traduz nomes legíveis (ex.: \`google.com\`) para endereços **IP** numéricos para que o navegador encontre o servidor correto.`;
      }
      if (nq.includes('hash') || nq.includes('sha256')) {
        return `Uma **função hash criptográfica** (como **SHA-256**) transforma qualquer entrada em uma assinatura fixa irreversível (*one-way*). Mesmo mudando 1 único bit na entrada, o hash muda completamente — ideal para armazenar senhas/chaves com segurança sem salvar o texto original.`;
      }
      if (nq.includes('jwt') || nq.includes('bearer') || nq.includes('oauth')) {
        return `**Autenticação Stateless com Bearer / JWT / OAuth:**\n\n- **Bearer Token:** O cliente envia \`Authorization: Bearer <chave>\` em cada requisição HTTP, eliminando a necessidade de cookies de sessão.\n- **JWT:** Token assinado em 3 partes (*Header.Payload.Signature*) que permite verificar identidade sem consultar sessão em memória.\n- **OAuth 2.0:** Protocolo padrão para conceder acesso limitado a APIs de terceiros sem expor a senha do usuário.`;
      }
      return `Na base da **Web e Segurança**:\n\n- **DNS + TCP/IP:** Resolve o domínio para um IP e garante entrega confiável em pacotes.\n- **HTTPS (HTTP + TLS):** Criptografa todo o tráfego entre cliente e servidor contra interceptação.\n- **Boas práticas:** Validação estrita de entrada, consultas parametrizadas (contra *SQL Injection*), CORS bem configurado e armazenamento de segredos via hash/variáveis de servidor.${
        verbose
          ? `\n\n### O que acontece em 1 requisição HTTPS passo a passo\n1. **Resolução DNS:** O navegador descobre o IP do servidor.\n2. **Handshake TCP + TLS:** Estabelece conexão e negocia chaves simétricas de criptografia com certificado digital.\n3. **Requisição HTTP:** Envia método (\`GET\`, \`POST\`), caminho, cabeçalhos (\`Authorization\`, \`Content-Type\`) e corpo JSON.\n4. **Resposta:** O servidor valida permissões, processa a lógica e retorna status (\`200\`, \`401\`, \`404\`, \`500\`) + JSON.`
          : ''
      }`;
    }
  },
  {
    id: 'ai_hardware_chips',
    keywords: [
      'tpu',
      'nvidia',
      'cuda',
      'vram',
      'h100',
      'b200',
      'nvme',
      'ddr5',
      'overclock',
      'arm',
      'x86',
      'transistor',
      'semicondutor',
      'chip',
      'litografia'
    ],
    samplePhrases: [
      'por que redes neurais usam gpu e tpu',
      'o que é vram em inteligência artificial',
      'diferença entre processadores arm e x86',
      'o que é aceleração de cálculos via cuda'
    ],
    respond: (_q, nq, verbose) => {
      if (nq.includes('vram')) {
        return `**VRAM** é a memória ultrarrápida dedicada da placa de vídeo (GPU). Em modelos de IA grandes como 100B parâmetros, a VRAM precisa comportar os pesos do modelo e o **KV Cache** do contexto — quanto mais VRAM e largura de banda (HBM3/HBM3e), mais rápido e longo é o raciocínio.`;
      }
      if (nq.includes('arm') || nq.includes('x86')) {
        return `**x86 vs. ARM:**\n\n- **x86-64 (Intel/AMD):** Conjunto de instruções complexo (CISC), dominante em desktops gamer e servidores tradicionais de alta potência.\n- **ARM (Apple Silicon, smartphones, AWS Graviton):** Arquitetura RISC com altíssima eficiência energética por watt.`;
      }
      return `Modelos de **100B parâmetros** dependem de **GPUs (como NVIDIA H100/B200 com CUDA)** e **TPUs do Google** porque redes neurais executam trilhões de multiplicações de matrizes em paralelo.\n\n- **CPU:** Excelente em tarefas sequenciais e controle lógico com poucos núcleos muito rápidos.\n- **GPU / TPU:** Milhares de núcleos especializados + memória HBM de altíssima largura de banda para calcular atenção e camadas MLP simultaneamente.${
        verbose
          ? `\n\n### Estimativa de memória para um modelo de 100B\n- Em **FP16/BF16** (2 bytes por parâmetro): ~**200 GB** só para pesos + espaço extra para o KV Cache de 128K tokens.\n- Com **quantização INT8 / FP8** e **Grouped-Query Attention (GQA 64Q/8KV)**: cai para cerca de ~**100 GB** nos pesos com redução de ~8x no KV Cache, viabilizando inferência ágil em clusters no servidor.`
          : ''
      }`;
    }
  },
  {
    id: 'physics_chemistry',
    keywords: [
      'fisica quantica',
      'mecanica quantica',
      'termodinamica',
      'entropia',
      'atomo',
      'eletron',
      'proton',
      'neutron',
      'tabela periodica',
      'quimica',
      'eletricidade',
      'corrente eletrica',
      'voltagem',
      'velocidade da luz',
      'big bang',
      'marte',
      'exoplaneta'
    ],
    samplePhrases: [
      'o que é física quântica',
      'o que é entropia',
      'como funciona um átomo',
      'qual a velocidade da luz',
      'o que foi o big bang'
    ],
    respond: (_q, nq, verbose) => {
      if (nq.includes('quantica')) {
        return `A **Física Quântica** descreve o comportamento da matéria e da energia em escala subatômica, onde a intuição clássica falha:\n\n- **Quantização:** Energia é trocada em pacotes discretos (*quanta*, como fótons).\n- **Dualidade onda-partícula:** Elétrons e fótons exibem tanto comportamento de onda (interferência) quanto de partícula.\n- **Superposição & Incerteza:** Antes da medição, o sistema é descrito por uma função de onda de probabilidades (Princípio da Incerteza de Heisenberg).`;
      }
      if (nq.includes('entropia') || nq.includes('termodinamica')) {
        return `Na **Termodinâmica**, a **entropia** mede o grau de dispersão de energia (ou desordem estatística) de um sistema. Pela **2ª Lei da Termodinâmica**, em um sistema isolado a entropia tende a aumentar — por isso o calor flui naturalmente do corpo quente para o frio, nunca o inverso sem trabalho externo.`;
      }
      if (nq.includes('velocidade da luz')) {
        return `A **velocidade da luz no vácuo ($c$)** é exatamente **299.792.458 m/s** (~300 mil km/s). Segundo a Relatividade Especial, é o limite máximo de velocidade para qualquer informação ou matéria com massa no universo.`;
      }
      if (nq.includes('big bang')) {
        return `O **Big Bang** (há cerca de **13,8 bilhões de anos**) não foi uma explosão *no* espaço, mas a **expansão do próprio espaço-tempo** a partir de um estado extremamente denso e quente, dando origem às partículas, átomos leves (hidrogênio e hélio), estrelas e galáxias.`;
      }
      return `Na **Física e Química**, toda matéria comum é composta por **átomos** (núcleo de prótons e nêutrons cercado por nuvens de elétrons), cujas ligações químicas explicam desde reações simples até a eletricidade e a energia térmica.${
        verbose
          ? `\n\n### Conexão entre escala micro e macro\n1. **Elétrons de valência:** Definem como os elementos da Tabela Periódica se ligam (ligação iônica, covalente ou metálica).\n2. **Conservação de energia:** Energia nunca é criada nem destruída — apenas convertida entre cinética, térmica, química, elétrica e radiação.`
          : ''
      }`;
    }
  },
  {
    id: 'math_stats_calculus',
    keywords: [
      'estatistica',
      'probabilidade',
      'media',
      'mediana',
      'desvio padrao',
      'calculo',
      'derivada',
      'integral',
      'algebra linear',
      'trigonometria',
      'seno',
      'cosseno',
      'pitagoras',
      'bhaskara',
      'logaritmo'
    ],
    samplePhrases: [
      'o que é derivada e integral',
      'diferença entre média e mediana',
      'o que é desvio padrão',
      'como funciona o teorema de pitágoras'
    ],
    respond: (_q, nq) => {
      if (nq.includes('derivada') || nq.includes('integral') || nq.includes('calculo')) {
        return `No **Cálculo Diferencial e Integral**:\n\n- **Derivada ($f'(x)$):** Mede a **taxa de variação instantânea** (a inclinação da reta tangente em um ponto — ex.: velocidade é a derivada da posição no tempo).\n- **Integral ($\\int f(x)\\,dx$):** Mede o **acúmulo total** ou área sob a curva (processo inverso da derivada pelo Teorema Fundamental do Cálculo).`;
      }
      if (nq.includes('media') || nq.includes('mediana') || nq.includes('desvio padrao') || nq.includes('estatistica')) {
        return `Em **Estatística Descritiva**:\n\n- **Média:** Soma dos valores dividida pela quantidade (sensível a valores extremos/*outliers*).\n- **Mediana:** Valor exato do meio quando os dados estão ordenados (muito mais robusta para salários ou preços).\n- **Desvio Padrão:** Indica o quanto os dados costumam se espalhar em relação à média.`;
      }
      if (nq.includes('pitagoras')) {
        return `O **Teorema de Pitágoras** vale para qualquer triângulo retângulo: o quadrado da hipotenusa ($c$) é igual à soma dos quadrados dos catetos ($a$ e $b$):\n\n$$c^2 = a^2 + b^2$$`;
      }
      return `Na **Matemática Aplicada**, álgebra linear (vetores e matrizes), cálculo (derivadas e gradientes) e probabilidade formam a base exata por trás de engenharia, finanças e modelos Transformer de IA.`;
    }
  },
  {
    id: 'design_ux_product',
    keywords: [
      'ux',
      'ui',
      'design',
      'design system',
      'tipografia',
      'acessibilidade',
      'figma',
      'prototipo',
      'mvp',
      'saas',
      'usabilidade'
    ],
    samplePhrases: [
      'diferença entre ui e ux',
      'o que é um design system',
      'como melhorar a experiência do usuário',
      'o que é mvp'
    ],
    respond: (_q, nq) => {
      if (nq.includes('mvp')) {
        return `**MVP (*Minimum Viable Product*)** é a versão mais enxuta de um produto que entrega o valor principal para usuários reais, permitindo validar hipóteses rápidas antes de gastar meses construindo funções secundárias.`;
      }
      return `**UI vs. UX & Design de Produto:**\n\n- **UX (*User Experience*):** Como o produto funciona — clareza dos fluxos, velocidade para concluir tarefas, prevenção de erros e sensação geral.\n- **UI (*User Interface*):** A camada visual — tipografia legível, hierarquia de contraste, espaçamento consistente e feedback interativo claro.\n- **Regra de ouro:** Reduza fricção cognitiva e mantenha apenas o que ajuda o usuário a completar a ação.`;
    }
  },
  {
    id: 'business_career',
    keywords: [
      'curriculo',
      'entrevista',
      'emprego',
      'carreira',
      'startup',
      'scrum',
      'kanban',
      'okr',
      'roi',
      'cac',
      'ltv',
      'gestao de tempo',
      'lideranca',
      'negocios',
      'empresa',
      'vender'
    ],
    samplePhrases: [
      'dicas para entrevista de emprego',
      'como fazer um bom currículo',
      'diferença entre scrum e kanban',
      'o que é roi'
    ],
    respond: (_q, nq) => {
      if (nq.includes('curriculo') || nq.includes('entrevista')) {
        return `Para se destacar em **currículos e entrevistas**:\n\n1. **Mostre impacto mensurável:** Em vez de só listar tarefas, destaque resultados (*"reduziu tempo de resposta em 40%"*).\n2. **Método STAR nas respostas:** Explique **Situação**, **Tarefa**, **Ação** que você tomou e **Resultado** obtido.\n3. **Adapte à vaga:** Use as palavras-chave reais dos requisitos e leve 2–3 perguntas inteligentes sobre o time e desafios.`;
      }
      if (nq.includes('scrum') || nq.includes('kanban')) {
        return `**Scrum vs. Kanban:**\n\n- **Scrum:** Trabalha em ciclos fixos (*Sprints* de 1–4 semanas) com papéis definidos e cerimônias de planejamento e revisão.\n- **Kanban:** Fluxo contínuo visual em colunas (*A fazer / Fazendo / Feito*) com limite de trabalho em progresso (WIP), ideal para suporte e demandas variáveis.`;
      }
      return `Em **Negócios e Métricas**, clareza estratégica vem de acompanhar poucas métricas essenciais: **ROI** (retorno sobre investimento), **CAC** (custo de aquisição de cliente), **LTV** (valor do cliente ao longo do tempo) e validação constante com usuários reais.`;
    }
  },
  {
    id: 'health_neuroscience',
    keywords: [
      'proteina',
      'creatina',
      'hipertrofia',
      'musculacao',
      'treino',
      'cardio',
      'ansiedade',
      'estresse',
      'habitos',
      'dopamina',
      'neurociencia',
      'dieta',
      'calorias'
    ],
    samplePhrases: [
      'como criar bons hábitos',
      'como funciona a dopamina',
      'dicas para hipertrofia',
      'como lidar com ansiedade'
    ],
    respond: (_q, nq) => {
      if (nq.includes('dopamina') || nq.includes('habito')) {
        return `Na **Neurociência dos Hábitos**, a **dopamina** não é apenas prazer, mas o neurotransmissor da **antecipação e motivação**. Para consolidar um hábito novo: torne a deixa óbvia, reduza o atrito inicial (regra dos 2 minutos) e associe a uma recompensa imediata consistente.`;
      }
      if (nq.includes('hipertrofia') || nq.includes('musculacao') || nq.includes('proteina') || nq.includes('creatina')) {
        return `Os 3 pilares principais da **hipertrofia muscular**:\n\n1. **Sobrecarga progressiva:** Aumentar gradualmente carga, repetições ou qualidade de execução.\n2. **Proteína e energia adequadas:** Geralmente ~1,6 g a 2,2 g de proteína por kg corporal/dia (e hidratação constante).\n3. **Recuperação e sono:** O músculo cresce no descanso, não durante o exercício.\n\n*(Nota: para dieta ou suplementação individualizada, vale consultar um nutricionista ou médico.)*`;
      }
      return `Em **Saúde e Bem-Estar**, pequenas rotinas diárias — sono regular, exposição à luz natural pela manhã, movimento físico e respiração controlada em momentos de pico de estresse — trazem impacto muito maior do que metas extremas de curto prazo.`;
    }
  },
  {
    id: 'philosophy_geography',
    keywords: [
      'filosofia',
      'estoicismo',
      'socrates',
      'platao',
      'aristoteles',
      'nietzsche',
      'brasil',
      'amazonia',
      'efeito estufa',
      'aquecimento global',
      'clima',
      'fuso horario',
      'geografia'
    ],
    samplePhrases: [
      'o que é estoicismo',
      'como funciona o efeito estufa',
      'quem foi sócrates',
      'fatos sobre o brasil'
    ],
    respond: (_q, nq) => {
      if (nq.includes('estoicismo')) {
        return `O **Estoicismo** (de Zenão, Sêneca, Epiteto e Marco Aurélio) propõe focar nossa energia apenas no que **depende de nós** (nossas escolhas, atitudes e respostas) e aceitar com serenidade o que foge do nosso controle.`;
      }
      if (nq.includes('efeito estufa') || nq.includes('aquecimento')) {
        return `O **efeito estufa** é um fenômeno natural em que gases da atmosfera ($CO_2$, metano, vapor d'água) retêm parte do calor solar mantendo a Terra habitável. O problema atual é a **intensificação rápida** causada por emissões humanas (combustíveis fósseis e desmatamento), elevando a temperatura média global.`;
      }
      if (nq.includes('socrates') || nq.includes('platao') || nq.includes('aristoteles') || nq.includes('filosofia')) {
        return `Na **Filosofia Clássica Grega**: **Sócrates** popularizou o método de perguntas (*maiêutica*) para expor contradições; **Platão** investigou o mundo das ideias perfeitas e a justiça; e **Aristóteles** sistematizou a lógica, a ética prática e a observação empírica.`;
      }
      return `Em **Geografia e Cultura**, o **Brasil** tem 26 estados + o Distrito Federal, abrange o maior trecho da Floresta Amazônica (crucial para os "rios voadores" de chuva da América do Sul) e conta com 4 fusos horários oficiais.`;
    }
  },
  {
    id: 'writing_creative_craft',
    keywords: [
      'redacao',
      'enem',
      'copywriting',
      'roteiro',
      'worldbuilding',
      'rpg',
      'narrativa',
      'personagem',
      'brainstorming',
      'slogan'
    ],
    samplePhrases: [
      'dicas para redação do enem',
      'como criar um bom roteiro',
      'como desenvolver um personagem'
    ],
    respond: (_q, nq) => {
      if (nq.includes('enem') || nq.includes('redacao')) {
        return `Estrutura campeã para **Redação Dissertativo-Argumentativa (estilo ENEM)**:\n\n1. **Introdução:** Repertório sociocultural + apresentação clara da tese com 2 argumentos centrais.\n2. **Desenvolvimento 1 e 2:** Cada parágrafo defende um argumento com causa, consequência e exemplo concreto.\n3. **Conclusão (Proposta de Intervenção):** Responda **Agente + Ação + Meio/Modo + Finalidade + Detalhamento** respeitando os direitos humanos.\n\nQuer que eu rascunhe ou revise um tema específico com você?`;
      }
      return `Para criar **roteiros, histórias ou universos (RPG/worldbuilding)** envolventes: dê ao protagonista um objetivo claro e uma falha humana, estabeleça regras consistentes para o mundo e faça cada cena mudar algo importante na relação entre os personagens.`;
    }
  }
];

export function handleExtendedCodeSynthesis(normQuery: string, _combined: string): string | null {
  if (/\b(regex|expressao regular)\b/.test(normQuery)) {
    if (/\b(cpf)\b/.test(normQuery)) {
      return `Aqui está uma **Regex para validar o formato de CPF** (\`000.000.000-00\` ou 11 dígitos) em JavaScript:\n\n\`\`\`javascript\nconst cpfFormatoRegex = /^(?:\\d{3}\\.\\d{3}\\.\\d{3}-\\d{2}|\\d{11})$/;\nconsole.log(cpfFormatoRegex.test('123.456.789-00')); // true\n\`\`\``;
    }
    return `Aqui está uma **Regex prática para validar e-mail** em JavaScript/TypeScript:\n\n\`\`\`typescript\nconst emailRegex = /^[^\\s@]+@[^\\s@]+\\.[^\\s@]{2,}$/;\nconsole.log(emailRegex.test('usuario@exemplo.com')); // true\n\`\`\``;
  }

  if (/\b(gerador de senha|senha segura|password generator)\b/.test(normQuery)) {
    return `Aqui está um **gerador criptográfico de senhas seguras** usando \`crypto.getRandomValues\` (Web Crypto API):\n\n\`\`\`javascript\nfunction gerarSenha(tamanho = 16) {\n  const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789!@#$%&*';\n  const bytes = new Uint32Array(tamanho);\n  crypto.getRandomValues(bytes);\n  return Array.from(bytes, (b) => chars[b % chars.length]).join('');\n}\n\nconsole.log(gerarSenha(16));\n\`\`\``;
  }

  if (/\b(busca binaria|binary search|quicksort|ordenacao|sort)\b/.test(normQuery)) {
    return `Aqui está a **Busca Binária ($O(\\log n)$)** em TypeScript/JavaScript:\n\n\`\`\`typescript\nfunction buscaBinaria(lista: number[], alvo: number): number {\n  let esq = 0, dir = lista.length - 1;\n  while (esq <= dir) {\n    const meio = Math.floor((esq + dir) / 2);\n    if (lista[meio] === alvo) return meio;\n    if (lista[meio] < alvo) esq = meio + 1;\n    else dir = meio - 1;\n  }\n  return -1;\n}\n\nconsole.log(buscaBinaria([2, 5, 8, 12, 16, 23, 38], 16)); // índice 4\n\`\`\``;
  }

  if (/\b(rust)\b/.test(normQuery)) {
    return `Aqui está um exemplo idiomático em **Rust** usando \`struct\`, \`impl\` e \`Option\`:\n\n\`\`\`rust\nstruct Usuario {\n    nome: String,\n}\n\nimpl Usuario {\n    fn saudar(&self) -> String {\n        format!("Olá, {}! Rodando seguro em Rust.", self.nome)\n    }\n}\n\nfn main() {\n    let u = Usuario { nome: String::from("Nasser") };\n    println!("{}", u.saudar());\n}\n\`\`\``;
  }

  if (/\b(c\+\+|cpp)\b/.test(normQuery)) {
    return `Aqui está um exemplo moderno em **C++17** com \`std::vector\` e \`std::accumulate\`:\n\n\`\`\`cpp\n#include <iostream>\n#include <numeric>\n#include <vector>\n\nint main() {\n    std::vector<int> nums = {10, 20, 30, 40};\n    int soma = std::accumulate(nums.begin(), nums.end(), 0);\n    std::cout << "Soma: " << soma << std::endl;\n    return 0;\n}\n\`\`\``;
  }

  if (/\b(cronometro|timer|temporizador)\b/.test(normQuery)) {
    return `Aqui está um **Cronômetro funcional em HTML + JS** em arquivo único:\n\n\`\`\`html\n<!DOCTYPE html>\n<html lang="pt-BR">\n<body style="font-family:system-ui;background:#0f172a;color:#fff;display:grid;place-items:center;height:100vh;margin:0">\n  <div style="text-align:center">\n    <h1 id="t" style="font-variant-numeric:tabular-nums;font-size:48px">00:00</h1>\n    <button onclick="start()">Iniciar</button>\n    <button onclick="clearInterval(iv)">Pausar</button>\n    <button onclick="sec=0;t.textContent='00:00'">Zerar</button>\n  </div>\n  <script>\n    let sec = 0, iv;\n    function start() {\n      clearInterval(iv);\n      iv = setInterval(() => {\n        sec++;\n        t.textContent = String(Math.floor(sec/60)).padStart(2,'0') + ':' + String(sec%60).padStart(2,'0');\n      }, 1000);\n    }\n  </script>\n</body>\n</html>\n\`\`\``;
  }

  if (/\b(bash|terminal|comandos linux|comandos git)\b/.test(normQuery)) {
    if (/\bgit\b/.test(normQuery)) {
      return `Comandos **Git** essenciais no dia a dia:\n\n\`\`\`bash\ngit status                  # Ver arquivos modificados\ngit checkout -b nova-feat   # Criar e mudar de branch\ngit add . && git commit -m "feat: mensagem clara"\ngit pull --rebase origin main\ngit push -u origin nova-feat\n\`\`\``;
    }
    return `Comandos **Linux / Bash** mais úteis no servidor:\n\n\`\`\`bash\nls -la          # Listar arquivos e permissões\ngrep -rn "termo" src/  # Buscar texto no código\nps aux | grep node     # Ver processos ativos\ndf -h           # Espaço livre em disco\ncurl -i http://localhost:3000/api/nasser/status\n\`\`\``;
  }

  return null;
}

export function solveExtendedMathAndConversions(clean: string): string | null {
  const norm = normSimple(clean);

  // 1. Unit conversions: km <-> milhas
  const kmToMi = norm.match(/(\d+(?:[.,]\d+)?)\s*km\s+(?:para|em)\s+milhas?/);
  if (kmToMi) {
    const km = parseFloat(kmToMi[1].replace(',', '.'));
    const mi = Number((km * 0.621371).toFixed(4));
    return `**${km} km** equivalem a aproximadamente **${mi} milhas** (\`× 0,621371\`).`;
  }
  const miToKm = norm.match(/(\d+(?:[.,]\d+)?)\s*milhas?\s+(?:para|em)\s*km/);
  if (miToKm) {
    const mi = parseFloat(miToKm[1].replace(',', '.'));
    const km = Number((mi * 1.60934).toFixed(4));
    return `**${mi} milhas** equivalem a aproximadamente **${km} km** (\`× 1,60934\`).`;
  }

  // 2. kg <-> libras
  const kgToLb = norm.match(/(\d+(?:[.,]\d+)?)\s*(?:kg|quilos?)\s+(?:para|em)\s+(?:libras?|lbs?)/);
  if (kgToLb) {
    const kg = parseFloat(kgToLb[1].replace(',', '.'));
    const lb = Number((kg * 2.20462).toFixed(3));
    return `**${kg} kg** equivalem a **${lb} libras (lb)**.`;
  }
  const lbToKg = norm.match(/(\d+(?:[.,]\d+)?)\s*(?:libras?|lbs?)\s+(?:para|em)\s*(?:kg|quilos?)/);
  if (lbToKg) {
    const lb = parseFloat(lbToKg[1].replace(',', '.'));
    const kg = Number((lb / 2.20462).toFixed(3));
    return `**${lb} libras (lb)** equivalem a **${kg} kg**.`;
  }

  // 3. Storage: GB <-> MB / TB
  const gbToMb = norm.match(/(\d+(?:[.,]\d+)?)\s*gb\s+(?:para|em)\s*mb/);
  if (gbToMb) {
    const gb = parseFloat(gbToMb[1].replace(',', '.'));
    return `**${gb} GB** correspondem a **${gb * 1024} MB** em escala binária (ou **${gb * 1000} MB** em escala decimal SI).`;
  }
  const tbToGb = norm.match(/(\d+(?:[.,]\d+)?)\s*tb\s+(?:para|em)\s*gb/);
  if (tbToGb) {
    const tb = parseFloat(tbToGb[1].replace(',', '.'));
    return `**${tb} TB** correspondem a **${tb * 1024} GB** em escala binária (ou **${tb * 1000} GB** em escala decimal SI).`;
  }

  // 4. Factorial e.g. "5!" or "fatorial de 6"
  const factMatch = norm.match(/\bfatorial\s+de\s+(\d+)\b/) || clean.trim().match(/^(\d{1,2})!$/);
  if (factMatch) {
    const n = parseInt(factMatch[1], 10);
    if (n >= 0 && n <= 20) {
      let res = 1;
      for (let i = 2; i <= n; i++) res *= i;
      return `O fatorial **${n}!** é igual a **${res.toLocaleString('pt-BR')}**.`;
    }
  }

  // 5. Area of circle ("area do circulo de raio 5")
  const circleArea = norm.match(/area\s+d[eo]\s+circulo.*?\braio\s*(?:=|de)?\s*(\d+(?:[.,]\d+)?)/);
  if (circleArea) {
    const r = parseFloat(circleArea[1].replace(',', '.'));
    const area = Number((Math.PI * r * r).toFixed(4));
    return `A área de um círculo com raio **${r}** é **${area}** unidades quadradas (\`π × ${r}² ≈ ${area}\`).`;
  }

  // 6. Average speed ("120 km em 2 horas" / "velocidade media")
  const speedMatch = norm.match(/(\d+(?:[.,]\d+)?)\s*km\s+em\s+(\d+(?:[.,]\d+)?)\s*h(?:oras?)?/);
  if (speedMatch) {
    const dist = parseFloat(speedMatch[1].replace(',', '.'));
    const hrs = parseFloat(speedMatch[2].replace(',', '.'));
    if (hrs > 0) {
      const v = Number((dist / hrs).toFixed(2));
      return `Percorrendo **${dist} km** em **${hrs} h**, a velocidade média é **${v} km/h** (\`v = ΔS / Δt\`).`;
    }
  }

  return null;
}
