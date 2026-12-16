# Local demo shortcuts (GNU make). Windows without make: run the docker compose lines directly.
COMPOSE = docker compose -f infra/docker-compose.yml

.PHONY: demo demo-down demo-reset demo-logs test

demo:        ## build and start the local demo (db, seed, api, web), $$0
	$(COMPOSE) up --build -d
	@echo "Browser search: http://127.0.0.1:8880/web/   API: http://127.0.0.1:8800/docs"

demo-down:   ## stop the demo, keep the data
	$(COMPOSE) down

demo-reset:  ## stop the demo and delete its database volume
	$(COMPOSE) down -v

demo-logs:
	$(COMPOSE) logs -f api

test:
	uv run ruff check . && uv run pyright && uv run pytest
