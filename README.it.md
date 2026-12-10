# MetaSTGAT-Pro: controllo semaforico multi-agente

*[English](README.md)*

https://github.com/user-attachments/assets/2958974d-a6ba-4bca-8be8-4a4692ad3923

*Max-Pressure (a sinistra) e MetaSTGAT-Pro (a destra) sullo stesso traffico: griglia 3x3, 15 minuti simulati all'ora di punta. I veicoli diventano arancioni dopo 2 minuti fermi allo stesso incrocio, rossi dopo 5.*

Il codice della mia tesi magistrale: uno studio sperimentale sul reinforcement learning multi-agente per il controllo semaforico, centrato sul compromesso tra efficienza della rete (travel time medio), attesa massima di un singolo veicolo e generalizzazione a reti mai viste in training. L'architettura di partenza è **MetaSTGAT** ([Wang et al., 2022, Knowledge-Based Systems](https://doi.org/10.1016/j.knosys.2022.109166)), che coordina i semafori di una rete tramite graph attention, qui reimplementata da zero. Le varianti MetaSTGAT-Pro aggiungono feature di stato e un termine di reward per l'attesa nel caso peggiore; la tesi ne misura l'effetto variando il peso di quel termine, con uno studio di ablation e con un confronto tra meccanismi spaziali.

La tesi completa (in italiano) non è pubblicata; è disponibile su richiesta.

## Risultati

Risultati in simulazione (CityFlow) su sette configurazioni di test mai usate in training: reti sintetiche a griglia con dimensione, lunghezza delle corsie e densità di traffico diverse, ciascuna con media su 5 seed di traffico.

| | Fixed-Time | Max-Pressure | **MetaSTGAT-Pro** |
|---|---:|---:|---:|
| Attesa massima di un singolo veicolo | 1311 s | 1637 s | **792 s** |
| Travel time medio | | migliore | +1% rispetto a Max-Pressure |

Con il peso di riferimento nella reward (alpha = 0.08), l'attesa massima di un singolo veicolo è **più bassa del 52%** con MetaSTGAT-Pro che con Max-Pressure (Varaiya, 2013, una baseline reattiva di riferimento in letteratura), e il travel time medio della rete è più alto dell'1%.

Due studi successivi esaminano da quali componenti dipende questa differenza:

- **Ablation.** Togliendo solo i termini di stato e reward legati all'attesa massima, con architettura e training invariati, l'attesa massima è più alta dell'**85%**, vicina alla configurazione del paper originale.
- **Meccanismo spaziale.** Sostituendo la graph attention (GAT) con una convoluzione su grafo (GCN), a parità di reward e stato, l'attesa massima del modello GAT è più bassa del **54%** rispetto alla versione GCN. Uno strato SONAR (oscillatore sul Laplaciano del grafo) dà risultati simili a GAT con un meccanismo diverso.

## Limiti

- Tutte le reti sono griglie sintetiche regolari (da 4x4 a 6x6) con lo stesso limite di velocità su ogni corsia (40 km/h). Le reti reali hanno geometrie irregolari e tipi di strada diversi.
- Gli agenti leggono dal simulatore il numero esatto di veicoli e i tempi di attesa, fino a circa 144 m dalla linea di arresto. I sensori reali sono rumorosi e possono guastarsi, quindi questo livello di osservabilità non è garantito fuori dalla simulazione.
- Il confronto riguarda due baseline non apprese (Fixed-Time, Max-Pressure) e la configurazione originale di MetaSTGAT (`ablation_paper`); altri controllori basati su reinforcement learning, come CoLight o PressLight, non sono stati rieseguiti.

## Avvio rapido

Servono **Git** e **Docker**. CityFlow, il simulatore di traffico, si compila solo su Linux, quindi tutto gira in un container:

- Linux / macOS: Docker Engine o Docker Desktop, poi `./run.sh`.
- Windows: Docker Desktop, oppure Docker Engine dentro WSL2, poi `.\run.ps1` da PowerShell (se `docker` non è nel PATH di Windows inoltra il comando a WSL).

```bash
git clone --recursive https://github.com/minatialessio01/TrafficSignalControl.git
cd TrafficSignalControl

./run.sh build                           # costruisce l'immagine (una volta, circa 10 minuti)
./run.sh download-models                 # pesi allenati dei 13 modelli della tesi (circa 115 MB)
./run.sh evaluate metastgat_pro --quick  # 7 reti di test, qualche minuto
./run.sh demo metastgat_pro              # poi apri http://localhost:8080
```

Su Windows sostituisci `./run.sh` con `.\run.ps1` (se PowerShell blocca gli script, usa `powershell -ExecutionPolicy Bypass -File .\run.ps1 ...`). La demo simula il modello scelto su una griglia 4x4 all'ora di punta e apre il visualizzatore di replay di CityFlow nel browser (Spazio mette in pausa, frecce su/giù cambiano velocità, sinistra/destra avanzano di un passo).

## Comandi

| Comando | Cosa fa |
|---|---|
| `list` | Elenca model_id e gruppi |
| `download-models` | Scarica i pesi allenati in `models/` |
| `evaluate <modelli>` | Valuta con il protocollo della tesi: 38 episodi (3 reti di training + 7 di test x 5 seed di traffico). `--quick` esegue solo le 7 reti di test. Con più modelli genera anche i grafici di confronto |
| `train <modelli>` | Allena con il protocollo della tesi (100 episodi a rotazione su 3 varianti di training, selezione finale su 3 varianti di validazione), poi valuta. `--episodes N` per una prova breve |
| `demo <modello>` | Simula una rete e mostra il replay nel browser. `--config` sceglie un'altra rete, `--port` un'altra porta |
| `shell` | Apre una shell bash nel container |

`<modelli>` accetta uno o più model_id o il nome di un gruppo. I risultati vanno in `outputs/<model_id>/` (`test_summaries/` contiene un JSON per rete, `test_csv/` le righe per episodio), i grafici di confronto in `outputs/plots/`. Con `evaluate --from-training` si valutano i checkpoint allenati in locale invece dei pesi scaricati.

## Modelli

| model_id | Modello nella tesi | Gruppo |
|---|---|---|
| `metastgat_pro` | MetaSTGAT-Pro, alpha = 0.08 (modello di riferimento) | study1, study2, study3 |
| `metastgat_pro_alpha0.04`, `metastgat_pro_alpha0.00` | MetaSTGAT-Pro con peso minore dell'attesa massima nella reward | study1 |
| `ablation_paper` | Tutte le estensioni disattivate: replica fedele del paper originale | study2 |
| `ablation_environment` | Senza le modifiche all'MDP (reward, visibilità, feature di attesa, action mask) | study2 |
| `ablation_temporal` | Senza BPTT + burn-in nella meta-LSTM | study2 |
| `ablation_single_dqn` | DQN standard invece di Double DQN | study2 |
| `ablation_vanilla_buffer` | Senza prioritized replay, Huber loss, gradient clipping, warm-up, esplorazione ciclica | study2 |
| `metastgat_2l` | MetaSTGAT-Pro con 2 strati GAT | study3 |
| `metastgcn_1l`, `metastgcn_2l` | GAT sostituito da convoluzione su grafo, 1 o 2 strati | study3 |
| `metastsonar_l2`, `metastsonar_l4` | GAT sostituito da uno strato SONAR, 2 o 4 ricorrenze | study3 |
| `fixedtime`, `maxpressure` | Baseline non apprese | tutti gli studi, `baselines` |

Il gruppo `all` contiene tutti i modelli. I flag esatti di ogni run (preset, alpha, numero di strati, seed) sono in [scripts/registry.py](scripts/registry.py).

## Riproducibilità

- I numeri della tesi vengono dai training originali; i pesi scaricabili sono le reti selezionate di quei run (senza stato dell'ottimizzatore e replay buffer, quindi circa 9 MB a file invece di 60-130 MB).
- CityFlow è deterministico a parità di file di traffico, ma la hash randomization di Python cambia l'ordine di iterazione dei set di ID veicolo, e con esso l'ordine delle somme in virgola mobile e a volte la scelta di una fase. Le valutazioni della tesi sono state eseguite senza seed di hash fisso, quindi rivalutando una rete non si ottengono numeri identici bit per bit: su una singola rete il travel time medio varia di qualche punto percentuale tra un'esecuzione e l'altra (fino a circa il 9% per `metastgat_pro_alpha0.00` sulla rete 4x4 all'ora di punta). Sul protocollo completo da 38 episodi le differenze si compensano: rivalutando `metastgat_pro` si ottiene un travel time medio di test di 240,7 s (tesi: 241,0 s) e un'attesa massima di 780 s (tesi: 792 s). L'immagine Docker imposta `PYTHONHASHSEED=0`, così le esecuzioni ripetute al suo interno danno risultati identici bit per bit.
- Il training usa PyTorch su CPU: il run originale di `metastgat_pro` (100 episodi più la selezione finale) ha richiesto circa 2 ore.

## Struttura della repository

- **`src/environment/`**: wrapper di CityFlow che trasforma una rete multi-incrocio in un Dec-POMDP: stato, azione e reward per incrocio, l'action mask anti-starvation, la metrica di attesa massima.
- **`src/models/`**: MetaSTGAT e le due varianti dello studio spaziale, MetaSTGNN (convoluzione su grafo) e MetaSTSONAR (propagazione ondulatoria), più i moduli di meta-learning che generano i pesi per incrocio.
- **`src/agents/`**: l'agente DQN (Double DQN, prioritized replay, Huber loss, BPTT) e le baseline Fixed-Time e Max-Pressure.
- **`scripts/`**: `main.py` (il punto di ingresso dietro `run.sh`), `registry.py` (i modelli della tesi), `train.py` e `test.py` (utilizzabili direttamente per run personalizzati), grafici e generazione delle reti sintetiche. In `scripts/experiments/` ci sono gli script una tantum che hanno prodotto tabelle e figure specifiche della tesi.
- **`configs/`, `data/`**: configurazioni CityFlow, reti stradali e flussi di traffico di tutti gli scenari di training, validazione e test.
- **`descrizioni/`**: documentazione approfondita, un file per argomento:

  | File | Contenuto |
  |---|---|
  | [descrizione_src.md](descrizioni/descrizione_src.md) | Codice sorgente: ambiente MDP, architettura MetaSTGAT e sottomoduli, agenti, replay buffer, logger |
  | [descrizione_environment.md](descrizioni/descrizione_environment.md) | L'ambiente di simulazione: CityFlow, fasi verde/giallo/tutto rosso, l'MDP, ablation lato ambiente |
  | [descrizione_stato_meta_reward.md](descrizioni/descrizione_stato_meta_reward.md) | Stato, meta-learner (SMK/TMK) e reward del modello Pro |
  | [descrizione_metriche.md](descrizioni/descrizione_metriche.md) | Tutte le metriche di valutazione: travel time, trip completion, uso delle fasi, coda del travel time, attesa massima per direzione |
  | [descrizione_scripts.md](descrizioni/descrizione_scripts.md) | Gli script in `scripts/` e le loro opzioni |
  | [descrizione_configurazioni.md](descrizioni/descrizione_configurazioni.md) | Dataset e configurazioni: reti, flussi di traffico, densità calibrate, varianti multi-seed |
  | [descrizione_modelli.md](descrizioni/descrizione_modelli.md) | Catalogo dei modelli e confronto riga per riga tra codice e paper |
  | [descrizione_gcn_sonar.md](descrizioni/descrizione_gcn_sonar.md) | Lo studio sul meccanismo spaziale (GAT, GCN, SONAR): scelte progettuali |
  | [descrizione_letteratura_correlata.md](descrizioni/descrizione_letteratura_correlata.md) | Letteratura correlata (PressLight, MPLight, CoLight, AttendLight, MaCAR) |

CityFlow è un git submodule fissato sulla versione upstream [cityflow-project/CityFlow](https://github.com/cityflow-project/CityFlow); il motore non è modificato. È stato modificato solo il visualizzatore dei replay, vedi [tools/cityflow-viewer-patch](tools/cityflow-viewer-patch/README.md).

## Senza lo script di avvio

`run.sh` è un sottile involucro attorno a `docker run`. Il comando equivalente, dalla radice della repository:

```bash
docker build -t traffic-signal-control .
docker run --rm -it -v "$PWD":/workspace -w /workspace traffic-signal-control \
    python scripts/main.py evaluate metastgat_pro --quick
```

Dentro il container si possono usare direttamente anche `scripts/train.py` e `scripts/test.py`; `python scripts/train.py --help` elenca tutte le opzioni, compresi i singoli flag di ablation `--no-*`.

## Riferimento

```bibtex
@article{wang2022metastgat,
  title={Meta-learning based spatial-temporal graph attention network for traffic signal control},
  author={Wang, Min and Wu, Libing and Li, Man and Wu, Dan and Shi, Xiaochuan and Ma, Chao},
  journal={Knowledge-Based Systems},
  volume={250},
  pages={109166},
  year={2022},
  publisher={Elsevier}
}
```

## Licenza

MIT (vedi [LICENSE](LICENSE)) per il codice del progetto. CityFlow è incluso come submodule con la propria licenza.
