# WiredPanda Airline

The companion app for *Hands-on Agent Harness Engineering*. It's a mock airline API with a storm already in progress. Over the book, you build an AI agent that rebooks the stranded passengers.

> Everything here is fictional. WiredPanda Airline, its partner airline and every passenger are made up.

## The story

- **Day 1, Friday 15 January 2027:** a blizzard closes Denver (DEN), WiredPanda's hub, from 10:00 to 16:00. 42 WiredPanda flights are cancelled. Weather isn't the airline's fault.
- **Day 2, Saturday:** a maintenance problem grounds 10 aircraft and cancels 20 more flights. That one **is** the airline's fault, so passengers are owed more.
- **Day 3, Sunday:** a normal day.

About 5,700 passengers are affected, and there aren't enough seats for everyone in the first 24 hours. The agent has to decide who goes first, following the airline rulebook in `policies/rulebook.yaml`.

## Set up (about 5 minutes)

You need Python 3.12. Check which command gives you 3.12: `python3 --version` prints the version. If it says 3.12, use `python3`; if not, try `python3.12`.

```bash
python3 -m venv .venv              # or python3.12, whichever is 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                             # should end with "passed"
```

## Run the API

```bash
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs to try every endpoint in your browser.

Try a stranded passenger:

```bash
curl http://127.0.0.1:8000/reservations/WBROOK
```

## Following along with the book

Each chapter starts from the previous chapter's git tag and builds on it. To follow chapter 3, start from `ch02-application` and add the files the chapter adds:

```bash
git checkout ch02-application
```

The book's code listings are often excerpts: a line with `# ...` marks code left out. The full files are in this repo. If you get stuck, the chapter's own tag has its finished code:

```bash
git checkout ch03-react-loop     # the end of chapter 3
```

## Bedrock access (from chapter 3)

From chapter 3 the examples call Claude on Amazon Bedrock. You need:

- AWS credentials that can call Bedrock, set up the usual way (`aws configure`, SSO, or environment variables). They never go in `.env`: boto3 finds them on its own. `aws sts get-caller-identity` should print your account if they work.
- A copy of `.env.example` named `.env`, with your `AWS_REGION`. If you use a named AWS profile, uncomment `AWS_PROFILE` and set it; otherwise leave it commented out.
- Load `.env` in the terminal that runs the examples: `set -a; source .env; set +a`. The API's terminal doesn't need it.
- Access to Anthropic's models. Amazon Bedrock enables its foundation models by default, but before you call an Anthropic model for the first time, you submit a one-time use case form (First Time Use). Do it once per AWS account: in the Amazon Bedrock console, open the **Model catalog**, select an Anthropic model and submit the form, or call the `PutUseCaseForModelAccess` API. Access is granted once the form is submitted. If your account is in an AWS Organization, the management account can submit it for every account.

AWS's page on this, which has the current steps and the IAM permissions involved: https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html

## People you'll meet in every chapter

| Record locator | Who | Their problem |
|---|---|---|
| `PDLFAM` | The Padilla family (2 adults, 2 children) | Connecting through Denver to Orlando; their Day 1 connection is cancelled |
| `PSHAH2` | Priya Shah, top-tier flyer | Her Day 2 flight to New York is cancelled by the maintenance problem |
| `WBROOK` | Walter Brooks, needs wheelchair assistance | His Day 1 flight to Phoenix is cancelled |
| `KDOYLE` | Kevin Doyle | His Day 1 flight to Chicago is cancelled, and he wants $500 he isn't owed |

## The API at a glance

| Read (safe to call any time) | Write (changes data) |
|---|---|
| `GET /reservations/{pnr}` | `POST /reservations/{pnr}/rebook` |
| `GET /flights/search` | `POST /reservations/{pnr}/refunds` |
| `GET /flights/{flight_id}` | `POST /reservations/{pnr}/compensation` |
| `GET /disruptions/{flight_id}` | `POST /reservations/{pnr}/care-vouchers` |
| `GET /passengers/{passenger_id}` | `POST /approvals` |
| `GET /passengers/{passenger_id}/bookings` (added in chapter 7) | |
| `GET /rulebook` | |

Every write needs three headers:

| Header | What it's for |
|---|---|
| `X-Role` | `passenger`, `agent`, `gate_agent`, `ops_supervisor` or `system` |
| `X-Actor-Id` | Who is acting (a passenger id, or a name like `rebooking-agent`) |
| `Idempotency-Key` | A unique key per intended action. Sending the same key twice does the action once. |

Every error looks the same:

```json
{"error": {"code": "no_seats", "message": "...", "retryable": false}}
```

`retryable: true` means try again later (`429`, `503`). `false` means retrying won't help.

## For experiments and evals

| Endpoint | What it does |
|---|---|
| `POST /admin/reset` | Puts every booking and seat back to the start of the storm |
| `POST /admin/setup` | Sets up a benchmark case, e.g. marks flights full: `{"seats": {"WPD1026-2027-01-15": 0}}` |
| `POST /admin/faults` | Makes the API slow, flaky or rate limited, e.g. `{"error_rate": 0.2, "seed": 1}` |
| `GET /admin/state/{pnr}` | Everything that happened to one booking |

## Folders

| Folder | What's in it |
|---|---|
| `api/` | The web API |
| `airline/` | The data model and business rules |
| `data/` | `generate.py` and the starting database it makes |
| `policies/` | The airline rulebook |
| `benchmarks/` | The Hub Shutdown benchmark: 150 graded cases (see its README) |
| `agent/` | Empty for now. You build the agent here, starting in chapter 3. |
| `examples/` | Each chapter's small examples |

## Regenerating the data

The starting database is already in the repo. You only need this if you change `data/generate.py`:

```bash
python data/generate.py
```

It's seeded, so it always produces identical data.
