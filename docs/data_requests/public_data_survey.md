# Worldwide public data survey (web search, December 2026)

Method: regional web searches plus repository API checks. This is a survey of what is publicly downloadable, not an exhaustive census of 195 countries. Countries not listed returned no relevant public result. Nothing here has been downloaded unless the Status column says so.

Needs: A = 1/3-octave tire-pavement noise (CPX, OBSI), S = structural (FWD or deflection basin), R = roughness or texture, T = repeated visits on the same section.

| Country | A | S | R | T | Public source | Status |
|---|---|---|---|---|---|---|
| Italy (Tuscany) | yes (CPX, SPB bands 250 Hz to 8 kHz) | lab modulus only | IRI, ET, MPD | yes | https://zenodo.org/records/20525858 | downloaded, SHA-256 da0e6c24...4f4e |
| USA | overall dBA only (MnROAD, FL) | MnROAD PCC cells, LTPP | LTPP | yes | MnROAD data share, LTPP InfoPave | MnROAD files downloaded, no cell overlap |
| Canada | none | LTPP Canadian sections | Ontario and Alberta IRI and rut CSV (annual) | yes | https://data2.ontario.ca/dataset/pavement-condition-for-provincial-highways ; https://www.alberta.ca/international-roughness-index-and-rut-data | not downloaded |
| Belgium | Antwerp SPB broadband (no bands); Flanders CPX bands not published | none | none | no | https://zenodo.org/records/7904680 | not downloaded (13 GB audio) |
| Denmark | none | none | friction, texture, roughness (LiRA-CD) | partial | https://data.dtu.dk/articles/dataset/Data_subset_for_road_condition_modelling_-_reference_data/23097002 | not downloaded |
| Netherlands | provincial CPX line file, license unknown, access restricted | none | none | no | https://data.overheid.nl/en/dataset/73569-geluidemissie-verkeerslawaai--lijn-bestand--cpx-meetmethode | not downloaded |
| New Zealand | CPX spectra in PDF reports only | TSD research data only | none | partial | NZTA noise reports | no machine-readable data |
| Australia | none | TSD and FWD held by agencies | none public | no | Austroads reports | request needed |
| China | RIOHTrack CPXT in paper only | RIOHTrack FWD in paper only | none | yes | no download link found | request needed |
| Brazil | none | São Paulo FWD and IRI in thesis only | none | no | thesis PDF | request needed |
| Norway, Estonia, Thailand | none | study extracts | none | no | papers | author request needed |
| Africa (Kenya, Mozambique and others) | none | FWD and roughness in project PDFs | none | partial | AfCAP and ReCAP reports | PDF extraction only |
| UAE | none | unknown | FRAME IRI workbook | unknown | https://data.mendeley.com/datasets/dzrcp2nydd/1 | not inspected |
| Unknown country | none | Mendeley TSD basins, field data | none | no | https://data.mendeley.com/datasets/w399r7yfxp | not inspected |

Excluded as synthetic or non-field: simulated TSD data (Recherche Data Gouv 10.57745/QNUCI6), image-only distress datasets.

Conclusion: only Italy has public 1/3-octave noise with repeats. No country has public FWD matched to spectral noise. The multi-country paired design needs the data requests in data_request_letters.md.

## Targeted country checks (second pass)

| Country | Finding | Source |
|---|---|---|
| India | No open FWD, IRI or noise data. IRC:115-2014 is a standard, not data. | web search |
| Australia | Austroads and state TSD, FWD, roughness held by agencies, reports only. No CPX data found. | https://austroads.gov.au/publications/pavement/ap-t367-23 |
| New Zealand | State highway condition spreadsheets (CC BY 4.0) via annual reports; CPX raw files not public. Deflection and texture not confirmed as downloadable. | https://nzta.govt.nz/national-pavement-condition-annual-reports/ |
| South Africa | TSD vs FWD papers and CSIR slides only. No public data. | web search |
| England | DfT road condition statistics (aggregated SCANNER, TRACS, skid). No raw sections, no deflection, no noise. | https://www.data.gov.uk/collections/transport/road-conditions |
| France | Modelled strategic noise maps only (data.gouv.fr). No CPX or FWD data. | https://www.data.gouv.fr/datasets/cartes-de-bruit-strategiques-des-reseaux-routiers-et-ferroviaires-non-concedes-directive-europeenne-2002-49-ce |
| Germany | BASt ZEB condition data download and WFS exist; contents not verified. No CPX or FWD found. | https://www.bast.de/EN/Highway_Construction/Subjects/s5-IT-ZEB.html |
| Spain | CEDEX CPX work described in abstracts only. No dataset. | web search |
| Switzerland | Empa ODeSSA collects SPB, SEM and CPX raw data for authorities. Public availability unconfirmed (page returned 403). | https://www.empa.ch/web/s509/odessa |

## Targeted country checks (third pass)

| Country | Finding | Source |
|---|---|---|
| Poland | IBDiM CPX and OBSI reports (PDF, RID noise project); Gdansk University of Technology CPX papers. No datasets. | https://www.archiwum.gddkia.gov.pl/frontend/web/userfiles/articles/w/wyniki-projektu-rid-ochrona-prze_33468/Zadanie_1.pdf |
| Russia | Nothing found. | web search |
| Ukraine | Ukravtodor roughness Excel file named in an inventory document; public availability unconfirmed. | web search |
| Brazil | DNIT pavement management reports with IRI and FWD tables (PDF); a UnB dissertation with 8 sampling units. No raw data. | https://www.gov.br/dnit/pt-br/dadosabertos |
| Argentina | Nothing found. | web search |
| Nigeria | Nothing found (a Lagos-authored report used US TSD data). | web search |
| Egypt | Nothing found. | web search |
| Saudi Arabia, Qatar, Bahrain | Nothing found. | web search |
| UAE | FRAME IRI workbook (Khalifa University), contents not inspected. | https://data.mendeley.com/datasets/dzrcp2nydd/1 |
| Israel | Netivei Israel and Technion surveys (IRI, FWD, MPD) described in a slide deck only. | web search |
| USA (extra) | Tran-SET FWD files, 97 sections in TX, OK, NM, LA, AR (LSU Digital Commons); structural only. | https://trid.trb.org/view/1862530 |
