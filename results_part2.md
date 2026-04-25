# Part 2 Results

## Targeted Queries (against custom documents)

| ID | Query | Top Source | URL | Similarity | Corpus | Answer (first 2 sentences) | Grounded? |
|---|---|---|---|---|---|---|---|
| T01 | How does neuroplasticity allow the brain to reorganise ... | 01 Neuroplasticity | local://data/01_neuroplasticity.txt | 0.6613 | custom_only | Neuroplasticity allows the brain to reorganise itself after injury through various mechanisms, including synap | Yes |
| T02 | How does CRISPR-Cas9 use guide RNA to locate and edit s... | 02 Crispr Gene Editing | local://data/02_crispr_gene_editing.txt | 0.7661 | custom_only | CRISPR-Cas9 uses guide RNA to locate and edit specific DNA sequences by fusing two RNA molecules into a single | Yes |
| T03 | What are climate tipping points and why are the Amazon ... | 03 Climate Tipping Points | local://data/03_climate_tipping_points.txt | 0.7552 | custom_only | Climate tipping points refer to thresholds in the Earth's climate system beyond which a small additional chang | Yes |
| T04 | How do deep reinforcement learning agents use reward si... | 04 Deep Reinforcement Learni | local://data/04_deep_reinforcement_learning.txt | 0.7173 | custom_only | Deep reinforcement learning agents use reward signals and value functions to learn optimal policies through va | Yes |
| T05 | How do subduction zones at convergent plate boundaries ... | 05 Plate Tectonics Volcanoes | local://data/05_plate_tectonics_volcanoes.txt | 0.7052 | both | At convergent boundaries, plates move toward each other, and if an oceanic plate collides with a continental p | Yes |

## Cross-Corpus Queries (both Wiki and custom)

| ID | Query | Top Source | URL | Similarity | Corpus | Answer (first 2 sentences) | Grounded? |
|---|---|---|---|---|---|---|---|
| C01 | What biological mechanisms allow the brain to adapt and... | 01 Neuroplasticity | local://data/01_neuroplasticity.txt | 0.5393 | both | The biological mechanisms that allow the brain to adapt and recover from disease or physical damage include ne | Yes |
| C02 | How are gene-editing technologies changing the treatmen... | 02 Crispr Gene Editing | local://data/02_crispr_gene_editing.txt | 0.6590 | both | Gene-editing technologies, such as CRISPR, are changing the treatment of inherited diseases in humans by allow | Yes |
| C03 | What is the relationship between greenhouse gas emissio... | 03 Climate Tipping Points | local://data/03_climate_tipping_points.txt | 0.6165 | both | The relationship between greenhouse gas emissions and global temperature tipping points is that an increase in | Yes |
| C04 | How do learning algorithms in artificial intelligence r... | Learning | https://simple.wikipedia.org/wiki/Learning | 0.5116 | wiki_only | I do not know based on the provided context. 
Sources:
[1] Learning / https://simple.wikipedia.org/wiki/Learni | No |
| C05 | How does volcanic activity at tectonic plate boundaries... | 05 Plate Tectonics Volcanoes | local://data/05_plate_tectonics_volcanoes.txt | 0.6438 | both | Volcanic activity at tectonic plate boundaries can have significant effects on climate and human civilizations | Yes |
