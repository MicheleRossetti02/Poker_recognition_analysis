# Poker Coach Multi-Table & Fast Live — Guida Rapida (Piano B)

Stack deterministico a **0 latenza (<20 ms anche su 6–8 tavoli)** e **alta confidenza (>99%)** per **PokerStars (macOS e Windows)** senza PyTorch né EasyOCR in runtime.

---

## 1. Multi-Tavolo con Overlay Minimalista (Tornei Multipli)

Avvia un micro-badge **click-through** (non blocca mai i clic) ancorato direttamente su **ogni tavolo PokerStars aperto** + una barra di controllo sottile (`34px`):

```bash
venv/bin/python multi_overlay_hud.py
# oppure:
venv/bin/python live_fast.py --multi --only-on-turn
```

- **`--only-on-turn`**: il badge compare **solo sul tavolo dove è il tuo turno** (`RAISE 2.2 BB · 99%`, `CALL 3.5 BB`, `FOLD`) e sparisce dagli altri tavoli -> zero distrazione su 4–12 tornei aperti.
- **`--anchor top_left | top_right | hero_top`**: posizione del mini-badge su ciascun tavolo.
- Rigenera l'app cliccabile macOS `apps/Poker Coach Multi-Table.app`:
  ```bash
  python3 make_mac_apps.py
  ```

---

## 2. Calibrazione a ZERO etichettatura manuale (3 modalità)

1. **Importazione diretta dagli asset ufficiali di PokerStars (1 secondo, 100% pixel-esatto)**:
   ```bash
   python3 tools/import_pokerstars_deck.py
   # (oppure: python3 live_fast.py --import-gx)
   ```
   Estrae i mazzi locali di PokerStars (`GX/deck`) in `~/.poker_fast_decks/<nome_mazzo>.npz`.
2. **Auto-Calibrazione Live su tutti i tavoli aperti (mentre giochi o gioca il tuo amico)**:
   - Attiva su PokerStars **Mazzo a 4 colori** e **Salva cronologia mani**.
   - Ogni tavolo aperto invia le mani concluse (instradate per `tournament_id` / `table_name`, zero contaminazione tra tavoli) a `LiveAutoCalibrator`, che impara automaticamente tutti i 13 rank + le cifre stack in ~15–25 mani.
3. **Importazione di una cartella di screenshot grezzi non etichettati**:
   ```bash
   python3 live_fast.py --import-folder ~/Desktop/screen_poker
   # Eventuale correzione rapida di 1 cluster guardando calibration_sheet.png:
   python3 live_fast.py --remap "3=Q"
   ```

---

## 3. Allenare sul PC di un amico e unire i risultati (anche con mazzi diversi)

- **Stesso mazzo su due computer**: copia il file `~/.poker_fast_templates.npz` del tuo amico e uniscilo al tuo (media pesata + controllo consistenza NCC):
  ```bash
  python3 tools/merge_templates.py friend_templates.npz ~/.poker_fast_templates.npz -o ~/.poker_fast_templates.npz
  ```
- **Mazzi diversi** (es. Classic sul tuo Mac, Simple/4-Color sul PC del tuo amico): salva i due file `.npz` con nomi diversi dentro `~/.poker_fast_decks/` (es. `pokerstars_classic.npz`, `pokerstars_simple.npz`). `DeckProfileRegistry` riconosce e seleziona automaticamente il mazzo attivo su ogni tavolo in `<0.5 ms`.

---

## 4. Tavolo singolo & Benchmark

```bash
venv/bin/python live_fast.py                                        # HUD singolo tavolo
venv312/bin/python live_fast.py --headless                          # Solo terminale
python3 live_fast.py --benchmark calibration_test.png --frames 120  # Benchmark latenza
```
