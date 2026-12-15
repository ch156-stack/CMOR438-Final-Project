# NBA service operations

## Start and verify

Follow the [browser setup](../README.md#run-the-nba-browser-locally) to serve the
frozen NBA bundles or start the synthetic container. Check `GET /health` for
the regression and classification model IDs. Submit `{"wins": 12,
"mean_scoring_margin": 2}` to `POST /predict` and check for finite projected wins,
three probabilities summing to one, both model IDs, and a request ID.

## Diagnose failures

The service validates task names, targets, features, and classifier class order
on startup. If startup fails, check the artifact path and compare the files to
the manifest before restarting. A request with 21 wins returns HTTP 422. The
container system test exercises that failure and preserves container logs.
Successful predictions emit an application log event with a request ID.
The application currently exposes health and model identity. Production latency,
error-rate alerting, and delayed-quality monitoring remain unverified.

## Rollback procedure

Restart the service against a previously verified pair of bundles with the
compatible source checkout and lockfile. After restart, confirm both expected
model IDs at `/health` and rerun the prediction and invalid-input checks.
The container check exercises the service with synthetic artifacts. A live
deployment rollback and incident exercise remain unverified.
