Google Cloud Billing catalog replies, cut small for tests.

Source: the full walk of Compute Engine's SKUs (service 6F81-5844-456A) Claude made with
Tony's key on 2026-12-12: GET https://cloudbilling.googleapis.com/v1/services/6F81-5844-456A/skus
?pageSize=5000&currencyCode=USD, 7 pages, 33,787 SKUs, 45.4 MB. No key is in any reply.

Kept, each SKU whole and as Google sent it (60 in all):
- the plain on-demand core and RAM SKU of e2, n1, n2, n2d, n4, g2 and a2, and the plain
  T4, L4 and A100 SKU, for us-central1 ("running in Americas") and europe-west4
  ("running in Netherlands");
- look-alikes the reduction must leave out: DWS, Spot, commitment, sole-tenant, reserved
  and custom SKUs of those (some on demand, some cheaper), an A100 80GB SKU, an N4D SKU,
  SKUs of other regions (Virginia, Belgium), a SKU priced per GBy.h and a two-tier
  network SKU whose first tier is $0.

Split in SKU id order, as Google pages them, over 3 pages of 20 with Google's own kind
of nextPageToken (the offset in base64); the last page's token is "", as in the walk.

skus-us-west2-africa-south1.json, cut from the same walk: the 34 plain on-demand core,
RAM and GPU SKUs "running in Los Angeles" (us-west2) and "running in Johannesburg"
(africa-south1), each whole, in one page with an empty token. Google's catalog prices
the T4, L4 and A100 there, but its GPU regions page offers only the T4 in us-west2 and
none of the three in africa-south1.
