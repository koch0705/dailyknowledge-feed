# dailyknowledge-feed

Articles for the Daily Knowledge Android app.

- `feed.json`: the cards and articles, newest day first. A daily task adds six each morning and keeps the last 30 days.
- `inbox.json`: topic requests, ratings and which deeper sections were opened. Written by the app, read by the daily task.
- `code/`: small programs that the articles link to. Each one has been run.
- `status.json`: when the daily task last ran and what it did.
- `check_feed.py`: run `python3 check_feed.py` before every commit. It stops a broken feed from being published.

## An article

| Field | Meaning |
| --- | --- |
| `id` | Date plus a short name, for example `2026-12-26-kmeans`. Never reused. |
| `kind` | `ML paper`, `New tech`, `Game`, `Wildcard` or `Long read` |
| `tint` | `blue` on the second ML paper of a day, otherwise empty |
| `title`, `summary` | Shown on the card. Summary is two short sentences at most. |
| `source`, `url` | Where the facts come from. `url` starts with `https://`. |
| `minutes` | Words in the body divided by 200, rounded up |
| `request` | If the article answers a request, that request copied exactly. Otherwise empty. |
| `art` | Name of a built-in drawing. Used only when `drawing` is empty. |
| `drawing` | The card's picture, as a list of shapes (below) |
| `body` | The short version, as blocks: `p` text, `h` heading, `code`, `link` (needs `url`), `check` (needs `answer`), `try` |
| `more` | One or two deeper sections that stay closed until tapped. Each has a `title`, `minutes` and `body`. |

## A drawing

The canvas is 318 wide and 210 high. Shapes are drawn in order.

- `{"t": "line", "d": "M 10 20 L 300 20", "c": "ink", "w": 4, "dash": false}`
- `{"t": "fill", "d": "M 10 10 L 90 10 L 50 80 Z", "c": "white"}`
- `{"t": "circle", "x": 159, "y": 105, "r": 40, "c": "ink"}`
- `{"t": "box", "x": 20, "y": 20, "w": 80, "h": 50, "r": 8, "c": "ink"}`

Paths use `M`, `L`, `C`, `Q` and `Z` with spaces between all numbers. Colours are `ink`, `white`, `card` (same as the card) and `red`.
