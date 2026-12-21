# Data request letters (drafts, not sent)

Status: drafts for the author to review, complete and send. Nothing here has been sent.
Placeholders in square brackets must be filled by the author. No recipient address was guessed.

## Common data specification (attach to every letter)

Minimum fields requested, per test section, preserved exactly as stored by the agency (section identifiers, lane and wheelpath codes, sub-cell suffixes and leading zeros must not be altered):

| Block | Fields | Needed for |
|---|---|---|
| Acoustic | CPX or OBSI run date, section ID, lane, direction, reference speed, tire type, air and pavement temperature, 1/3-octave band levels (at least 250 Hz to 8 kHz) and overall level | Spectral stream, calibration, forecasting target |
| Structural | FWD test date, section ID, station, load level, sensor offsets (mm), deflections D0 to D914 (um), pavement and air temperature | Structural stream, SCI/BDI/BCI/AREA |
| Texture | MPD or MTD, date, section ID | Covariate and ablation |
| Roughness | IRI, date, section ID | Covariate |
| History | Construction and maintenance event dates, layer types and thicknesses, traffic (AADT, heavy share) | Maintenance exclusion, stratification |

Scope: at least 30 sections with two or more repeated visits one or two years apart, ideally sections with both acoustic and FWD visits within 30 days of each other.

Use: academic, non-commercial research. Results are predictive only (no causal claims). Raw files are not redistributed. The agency and dataset will be cited and a SHA-256 manifest of received files is published instead of the data. The author will share the manuscript before submission on request.

## Letter template

Subject: Research data request: repeated tire-pavement noise and structural (FWD) measurements, [AGENCY]

Dear [CONTACT NAME OR DATA OFFICE],

I am a researcher in the Department of Civil Engineering Technology, Environmental Management and Safety at Rochester Institute of Technology, Rochester, NY, USA. I am preparing a peer-reviewed study on joint forecasting of pavement structural condition and tire-pavement acoustic evolution using only real measurements from several countries.

I am writing to ask whether [AGENCY] can share, for research use, repeated measurements of [LIST FROM TABLE BELOW] on the same road sections, together with the section identifiers, dates and maintenance history. A short data specification is attached. Even a partial extract, for example only the sections measured at least twice, would help.

I can sign a data-use agreement, restrict use to academic research, avoid redistributing the raw files, and acknowledge [AGENCY] in the publication. If a formal request form, fee or different contact applies, please let me know and I will follow that route.

Thank you for considering this request.

Sincerely,
S M Tanvir Faysal Alam Chowdhoury, Ph.D.
Department of Civil Engineering Technology, Environmental Management and Safety
Rochester Institute of Technology, Rochester, NY, USA
[AUTHOR EMAIL] | [AUTHOR PHONE, OPTIONAL]

## Recipient list and tailoring

Public pages below were located during the open-data search. Confirm the current contact on each page before sending.

| # | Country | Recipient | Ask for | Evidence it exists |
|---|---|---|---|---|
| 1 | New Zealand | NZ Transport Agency Waka Kotahi, noise and vibration research team | Raw CPX files (CPX:P1, 80 km/h, 1/3-octave spectra) for 2023 and 2024 surveys, texture added to the trailer in late 2023, and RAMM roughness, texture and deflection for the same sites | CPX reports state raw files are stored on the CPX trailer system: https://nzta.govt.nz/assets/Highways-Information-Portal/Technical-disciplines/Noise-and-vibration/Surfaces/Road-Surface-Noise-Corrections-Part-1-Large-CPX-Survey.pdf |
| 2 | Denmark | Vejdirektoratet (Danish Road Directorate), pavement and noise unit | Repeated CPX surveys of test sections and FWD or TSD data; related literature on noise performance over time | Road surface noise performance over time, J. Kragh: https://www.ioa.org.uk/system/files/proceedings/j_kragh_road_surface_noise_performance_over_time.pdf |
| 3 | Netherlands | Rijkswaterstaat (national) and Provincie Noord-Brabant (CPX line file) | CPX emission measurements by section and year, plus FWD from the same network | Provincial CPX dataset listing (license unknown, access restricted): https://data.overheid.nl/en/dataset/73569-geluidemissie-verkeerslawaai--lijn-bestand--cpx-meetmethode |
| 4 | Sweden | Trafikverket and VTI | Repeated CPX or OBSI plus FWD for test roads | None confirmed, ask for existence |
| 5 | Germany | BASt, Bergisch Gladbach | Repeated CPX plus FWD or TSD on motorway test sections | None confirmed, ask for existence |
| 6 | Italy | Authors of the Tuscany low-noise pavement dataset (CNR Pisa, ARPAT) | The repeated FWD, layer and any additional measurements behind Zenodo 20525858 | Public noise, IRI and MPD sheets already obtained under CC BY 4.0: https://zenodo.org/records/20525858 |
| 7 | USA | FHWA / Volpe OBSI database and TPF-5(135); MnROAD (MnDOT); UCPRC and Caltrans; NCAT; CDOT; NCDOT | OBSI 1/3-octave files by section and year; FWD for the same sections | MnROAD OBSI and FWD workbooks already obtained; no spectral band data and no cell overlap |
| 9 | Belgium (Flanders) | Agentschap Wegen en Verkeer (AWV), noise and vibration; BRRC; Ghent University acoustics group | CPX 1/3-octave dataset (315 Hz to 5 kHz, about 400 runs in 2025, one run per primary road in 2019) by section and year, plus FWD from the same network | AWV 2026 report states the CPX dataset holds overall and 1/3-octave values: https://wegenenverkeer.be/sites/default/files/uploads/documenten/rapport_wegdekcorrectietermen_2026.pdf |
| 8 | Canada | LTPP Canadian sections via InfoPave; provincial ministries (Ontario, Quebec, British Columbia) | FWD, profile and texture for LTPP Canadian sections; any CPX or OBSI | LTPP covers US and Canada: https://catalog.data.gov/dataset/long-term-pavement-performance-ltpp |

## Tracking table (author fills in)

| Recipient | Date sent | Contact name | Reply date | Outcome | Files received | SHA-256 recorded in reports/data_provenance.json |
|---|---|---|---|---|---|---|
| | | | | | | |

## When data arrive

1. Place files unmodified under data/raw/<country>_<agency>/ (git-ignored).
2. Run the header inspection (`python -m src.stage0b_global_matching --inspect`) and fill config/data_schema.yaml and config/multistate.yaml only from the verified headers, then set verified: true.
3. Re-run the multi-state Stage 0B gate. Only a GO status unlocks modeling, figures and tables.

## Additional recipients (added after the worldwide survey)

Use the same template and the common data specification above.

| # | Country | Recipient | Ask for | Evidence |
|---|---|---|---|---|
| 10 | Poland | IBDiM; Gdansk University of Technology (acoustics); GDDKiA | Repeated CPX and OBSI measurements from the RID noise project plus FWD for the same sections | https://www.archiwum.gddkia.gov.pl/frontend/web/userfiles/articles/w/wyniki-projektu-rid-ochrona-prze_33468/Zadanie_1.pdf |
| 11 | Switzerland | Empa Acoustics and Noise Control (ODeSSA); FEDRO (ASTRA) | ODeSSA CPX raw data by section and year plus FWD | https://www.empa.ch/web/s509/odessa |
| 12 | Germany | BASt, ZEB; TU Dresden; RWTH | CPX and FWD or TSD by section and year; ZEB data field list | https://www.bast.de/EN/Highway_Construction/Subjects/s5-IT-ZEB.html |
| 13 | France | Cerema; Universite Gustave Eiffel | CPX and deflection (Tigre3D, FWD) for the same sections | https://www.data.gouv.fr/datasets/cartes-de-bruit-strategiques-des-reseaux-routiers-et-ferroviaires-non-concedes-directive-europeenne-2002-49-ce |
| 14 | Spain | CEDEX | CPX data on the national road network plus FWD | CEDEX CPX work cited in SEA conference abstracts |
| 15 | United Kingdom | National Highways; TRL; Transport Scotland | Section-level SCANNER, TRACS, skid and any CPX or deflectograph data | https://www.data.gov.uk/collections/transport/road-conditions |
| 16 | Australia | ARRB; Transport for NSW; Queensland TMR; Main Roads WA | Repeated TSD or FWD, texture and any CPX | https://austroads.gov.au/publications/pavement/ap-t367-23 |
| 17 | India | CRRI; NHAI; IIT road research groups | FWD, IRI and any noise data | IRC:115-2014 covers FWD practice |
| 18 | South Africa | CSIR; SANRAL | FWD, TSD, roughness, HVS and LTPP data | CSIR and SANRAL RPF presentations |
| 19 | Brazil | DNIT (IPR); UnB | IRI and FWD basins by section and year | https://www.gov.br/dnit/pt-br/dadosabertos |
| 20 | Argentina | Vialidad Nacional | FWD, IRI and noise if measured | none found |
| 21 | Russia, Ukraine | Rosavtodor, MADI; Ukravtodor | FWD, roughness and noise if measured | Ukravtodor roughness file named in an inventory document |
| 22 | Nigeria, Egypt | Federal Ministry of Works; Egyptian General Authority for Roads | FWD, IRI and noise if measured | none found |
| 23 | Saudi Arabia, Qatar, UAE, Bahrain | Ministry of Transport; Ashghal; KFUPM; Khalifa University | FWD, IRI and noise if measured; FRAME IRI authors for the underlying FWD | https://data.mendeley.com/datasets/dzrcp2nydd/1 |
| 24 | Israel | Netivei Israel; Technion | FWD, IRI, MPD and noise from the deterioration-models project | Technion and Netivei slide deck |
| 25 | China | RIOHTrack authors | CPXT noise data and full 4-sensor basins to match the open deflection dataset | https://doi.org/10.57760/sciencedb.10782 |
