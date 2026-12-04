<?php

/**
 * @file
 * Export report final + classify corpus for offline training and analysis.
 *
 * Only reports that went through auto-classification are exported. Other
 * reports are available from the ReliefWeb API with the same final title,
 * format and metadata, so they are not exported here.
 *
 * Corpus:
 *   - report nodes whose first revision (MIN vid) has
 *     revision_timestamp >= --since (default: 2025-05-01 00:00:00 UTC)
 *   - latest revision (MAX vid) moderation_status in published, to-review
 *   - a completed row in ocha_content_classification_progress
 *     (status = completed); the script exits when that table does not exist
 *
 * Each row:
 *   - classified: always 1 (read by rwcf-build-corpus and rwcf-fetch-previews)
 *   - final_* snapshot from MAX(vid)
 *   - classify_* snapshot from ocha_content_classification_progress
 *     entity_revision_id (the revision that was classified)
 *
 * Processes nids in small batches and appends JSONL so bodies are not all
 * held in memory at once.
 *
 * Usage (run from the ReliefWeb Drupal site root via drush php:script;
 * options after -- are passed in local $extra):
 *   drush php:script /path/to/export-report-final-classify-corpus.php
 *   drush php:script /path/to/export-report-final-classify-corpus.php -- --since=2025-05-01
 *   drush php:script /path/to/export-report-final-classify-corpus.php -- --limit=100
 *   drush php:script /path/to/export-report-final-classify-corpus.php -- --output=public://exports/custom.jsonl
 *
 * Usage (drush php-eval):
 *   drush php-eval "$(cat /path/to/export-report-final-classify-corpus.php)"
 *
 * Options:
 *   --since=YYYY-MM-DD  Cutoff UTC date for first revision (default: 2025-05-01).
 *   --output=URI        public:// path (default: public://exports/report-final-classify-corpus-YYYYMMDD-HHMMSS.jsonl).
 *   --limit=N           Cap rows.
 *   --batch=N           Nids per processing/write batch (default: 500).
 *   --file-batch=N      Revision entity load size for file URLs (default: 50).
 */

declare(strict_types=1);

use Drupal\Core\Database\Statement\FetchAs;
use Drupal\Core\File\FileSystemInterface;
use Drupal\Core\Url;
use Drupal\reliefweb_files\Plugin\Field\FieldType\ReliefWebFile;

$since = "2025-05-01";
$limit = 0;
$batch = 500;
$file_batch = 50;
$output = NULL;

$script_args = (isset($extra) && is_array($extra)) ? $extra : [];
foreach ($script_args as $arg) {
  if (!is_string($arg)) {
    continue;
  }
  if (str_starts_with($arg, "--since=")) {
    $since = substr($arg, 8);
  }
  elseif (str_starts_with($arg, "--output=")) {
    $output = substr($arg, 9);
  }
  elseif (str_starts_with($arg, "--limit=")) {
    $limit = max(0, (int) substr($arg, 8));
  }
  elseif (str_starts_with($arg, "--batch=")) {
    $batch = max(1, (int) substr($arg, 8));
  }
  elseif (str_starts_with($arg, "--file-batch=")) {
    $file_batch = max(1, (int) substr($arg, 13));
  }
}

$since_dt = \DateTimeImmutable::createFromFormat("!Y-m-d", $since, new \DateTimeZone("UTC"));
if ($since_dt === FALSE || $since_dt->format("Y-m-d") !== $since) {
  echo "Failed to parse --since date (expected YYYY-MM-DD, got: {$since}).\n";
  return;
}
$since_ts = $since_dt->getTimestamp();

$file_system = \Drupal::service("file_system");
assert($file_system instanceof FileSystemInterface);

$export_dir = "public://exports";
if ($output === NULL || $output === "") {
  $output = $export_dir . "/report-final-classify-corpus-" . gmdate("Ymd-His") . ".jsonl";
}

$output_dir = dirname($output);
if (!str_starts_with($output_dir, "public://") && !str_starts_with($output, "public://")) {
  echo "Output must be a public:// URI (got: {$output}).\n";
  return;
}
if (!str_starts_with($output_dir, "public://")) {
  $output_dir = $export_dir;
}
if (!$file_system->prepareDirectory($output_dir, FileSystemInterface::CREATE_DIRECTORY | FileSystemInterface::MODIFY_PERMISSIONS)) {
  echo "Could not prepare directory: {$output_dir}\n";
  return;
}
$dir_realpath = $file_system->realpath($output_dir);
if ($dir_realpath === FALSE || $dir_realpath === "") {
  echo "Could not resolve realpath for: {$output_dir}\n";
  return;
}
$filename = basename($output);
$filepath = $dir_realpath . "/" . $filename;
$uri = rtrim($output_dir, "/") . "/" . $filename;

$database = \Drupal::database();
$has_progress_table = $database->schema()->tableExists("ocha_content_classification_progress");
if (!$has_progress_table) {
  echo "Table ocha_content_classification_progress not found; nothing to export.\n";
  return;
}

echo "Selecting report corpus (first revision >= {$since} UTC, latest published/to-review, completed classification)...\n";

// Lightweight index only (no bodies). Safe to hold for ~50k rows.
$candidates = [];
foreach ($database->query("
  SELECT
    agg.nid AS nid,
    agg.latest_vid AS latest_vid
  FROM (
    SELECT
      nr.nid AS nid,
      MIN(nr.vid) AS first_vid,
      MAX(nr.vid) AS latest_vid
    FROM {node_revision} AS nr
    INNER JOIN {node_field_data} AS nfd
      ON nfd.nid = nr.nid
      AND nfd.type = :bundle
      AND nfd.default_langcode = 1
    GROUP BY nr.nid
  ) AS agg
  INNER JOIN {node_revision} AS nr_first
    ON nr_first.nid = agg.nid
    AND nr_first.vid = agg.first_vid
  INNER JOIN {node_field_revision} AS nfr
    ON nfr.nid = agg.nid
    AND nfr.vid = agg.latest_vid
    AND nfr.default_langcode = 1
  WHERE nr_first.revision_timestamp >= :since_ts
    AND nfr.moderation_status IN (:statuses[])
    AND EXISTS (
      SELECT 1
      FROM {ocha_content_classification_progress} AS ccp
      WHERE ccp.entity_type_id = :entity_type_id
        AND ccp.entity_bundle = :entity_bundle
        AND ccp.status = :classification_status
        AND ccp.entity_id = agg.nid
    )
  ORDER BY agg.nid ASC
", [
  ":bundle" => "report",
  ":since_ts" => $since_ts,
  ":statuses[]" => ["published", "to-review"],
  ":entity_type_id" => "node",
  ":entity_bundle" => "report",
  ":classification_status" => "completed",
])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
  $candidates[] = [
    "nid" => (int) $row["nid"],
    "final_vid" => (int) $row["latest_vid"],
  ];
}

if ($candidates === []) {
  echo "No matching report nodes found.\n";
  return;
}

if ($limit > 0 && count($candidates) > $limit) {
  $candidates = array_slice($candidates, 0, $limit);
  echo "Limiting to " . count($candidates) . " rows (--limit={$limit}).\n";
}

$total = count($candidates);
echo "Matched {$total} classified report nodes. Processing in batches of {$batch}.\n";

echo "Loading term maps...\n";

$term_names = $database->query("
  SELECT tid, name
  FROM {taxonomy_term_field_data}
  WHERE vid IN (:vids[])
    AND default_langcode = 1
", [
  ":vids[]" => ["content_format", "language", "source", "organization_type"],
])?->fetchAllKeyed() ?? [];

$term_label = static function (?int $tid) use ($term_names): string {
  if ($tid === NULL || $tid <= 0) {
    return "";
  }
  return $term_names[$tid] ?? ("tid:" . $tid);
};

$source_shortnames = $database->query("
  SELECT entity_id AS tid, field_shortname_value AS shortname
  FROM {taxonomy_term__field_shortname}
  WHERE deleted = 0
    AND delta = 0
")?->fetchAllKeyed() ?? [];

$source_type_tids = $database->query("
  SELECT entity_id AS tid, field_organization_type_target_id AS type_tid
  FROM {taxonomy_term__field_organization_type}
  WHERE deleted = 0
    AND delta = 0
")?->fetchAllKeyed() ?? [];

echo "Loading editor uid set (current + historical)...\n";

$editor_uids = [];
foreach ($database->query("
  SELECT DISTINCT entity_id AS uid
  FROM {user__roles}
  WHERE roles_target_id = :role
", [":role" => "editor"])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
  $editor_uids[(int) $row["uid"]] = TRUE;
}
if ($database->schema()->tableExists("reliefweb_user_history")) {
  foreach ($database->query("
    SELECT DISTINCT uid
    FROM {reliefweb_user_history}
    WHERE roles IS NOT NULL
      AND CONCAT(CHAR(44), roles, CHAR(44)) LIKE :role_like
  ", [":role_like" => "%,editor,%"])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
    $editor_uids[(int) $row["uid"]] = TRUE;
  }
}
echo "Editor uids: " . count($editor_uids) . "\n";

$empty_snap = static function (int $vid = 0): array {
  return [
    "vid" => $vid,
    "nid" => 0,
    "title" => "",
    "body" => "",
    "moderation_status" => "",
    "revision_timestamp" => NULL,
    "revision_uid" => 0,
    "format_tid" => NULL,
    "format_name" => "",
    "language_tid" => NULL,
    "language_name" => "",
    "source_tid" => NULL,
    "source_shortname" => "",
    "source_type" => "",
    "has_file" => FALSE,
    "page_count" => NULL,
    "file_uuid" => "",
    "file_item_uuid" => "",
    "file_name" => "",
    "file_url" => "",
  ];
};

$fmt_ts = static function (?int $ts): string {
  return $ts === NULL || $ts <= 0 ? "" : gmdate("Y-m-d H:i:s", $ts);
};

$snapshot_final = static function (?array $snap) use ($editor_uids, $fmt_ts): array {
  if ($snap === NULL) {
    return [
      "final_nid" => "",
      "final_vid" => "",
      "final_revision_timestamp" => "",
      "final_moderation_status" => "",
      "final_title" => "",
      "final_source_id" => "",
      "final_source_shortname" => "",
      "final_source_type" => "",
      "final_file_url" => "",
      "final_file_page_count" => "",
      "final_has_file" => "",
      "final_content_format_id" => "",
      "final_content_format_name" => "",
      "final_language_id" => "",
      "final_language_name" => "",
      "final_body" => "",
      "final_is_editor" => "",
    ];
  }
  $has_file = !empty($snap["has_file"]);
  $uid = (int) ($snap["revision_uid"] ?? 0);
  return [
    "final_nid" => (string) ($snap["nid"] ?? ""),
    "final_vid" => (string) $snap["vid"],
    "final_revision_timestamp" => $fmt_ts($snap["revision_timestamp"] ?? NULL),
    "final_moderation_status" => (string) $snap["moderation_status"],
    "final_title" => (string) $snap["title"],
    "final_source_id" => $snap["source_tid"] === NULL ? "" : (string) $snap["source_tid"],
    "final_source_shortname" => (string) $snap["source_shortname"],
    "final_source_type" => (string) $snap["source_type"],
    "final_file_url" => $has_file ? (string) $snap["file_url"] : "",
    "final_file_page_count" => ($has_file && $snap["page_count"] !== NULL) ? (string) $snap["page_count"] : "",
    "final_has_file" => $has_file ? "1" : "0",
    "final_content_format_id" => $snap["format_tid"] === NULL ? "" : (string) $snap["format_tid"],
    "final_content_format_name" => (string) $snap["format_name"],
    "final_language_id" => $snap["language_tid"] === NULL ? "" : (string) $snap["language_tid"],
    "final_language_name" => (string) $snap["language_name"],
    "final_body" => $has_file ? "" : (string) $snap["body"],
    "final_is_editor" => ($uid > 0 && isset($editor_uids[$uid])) ? "1" : "0",
  ];
};

$snapshot_classify = static function (?array $snap, array $updated_fields) use ($fmt_ts): array {
  if ($snap === NULL) {
    return [
      "classify_vid" => "",
      "classify_revision_timestamp" => "",
      "classify_moderation_status" => "",
      "classify_title" => "",
      "classify_source_id" => "",
      "classify_source_shortname" => "",
      "classify_source_type" => "",
      "classify_file_url" => "",
      "classify_file_page_count" => "",
      "classify_has_file" => "",
      "classify_content_format_id" => "",
      "classify_content_format_name" => "",
      "classify_language_id" => "",
      "classify_language_name" => "",
      "classify_body" => "",
      "classify_updated_fields" => "",
    ];
  }
  $has_file = !empty($snap["has_file"]);
  $fields = [];
  foreach ($updated_fields as $field) {
    if (is_string($field) && $field !== "") {
      $fields[] = $field;
    }
  }
  return [
    "classify_vid" => (string) $snap["vid"],
    "classify_revision_timestamp" => $fmt_ts($snap["revision_timestamp"] ?? NULL),
    "classify_moderation_status" => (string) $snap["moderation_status"],
    "classify_title" => (string) $snap["title"],
    "classify_source_id" => $snap["source_tid"] === NULL ? "" : (string) $snap["source_tid"],
    "classify_source_shortname" => (string) $snap["source_shortname"],
    "classify_source_type" => (string) $snap["source_type"],
    "classify_file_url" => $has_file ? (string) $snap["file_url"] : "",
    "classify_file_page_count" => ($has_file && $snap["page_count"] !== NULL) ? (string) $snap["page_count"] : "",
    "classify_has_file" => $has_file ? "1" : "0",
    "classify_content_format_id" => $snap["format_tid"] === NULL ? "" : (string) $snap["format_tid"],
    "classify_content_format_name" => (string) $snap["format_name"],
    "classify_language_id" => $snap["language_tid"] === NULL ? "" : (string) $snap["language_tid"],
    "classify_language_name" => (string) $snap["language_name"],
    "classify_body" => $has_file ? "" : (string) $snap["body"],
    "classify_updated_fields" => implode("|", $fields),
  ];
};

$out_fh = fopen($filepath, "wb");
if ($out_fh === FALSE) {
  echo "Failed to open output file: {$filepath}\n";
  return;
}

echo "Writing {$uri} ...\n";

$storage = \Drupal::entityTypeManager()->getStorage("node");
$json_flags = JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES;
$written = 0;
$classified_count = 0;
$skipped_count = 0;
$file_url_ok = 0;
$file_url_fail = 0;
$batch_num = 0;
$batch_count = (int) ceil($total / $batch);

foreach (array_chunk($candidates, $batch) as $candidate_chunk) {
  $batch_num++;
  $reports = [];
  $nids = [];
  $final_vids = [];
  foreach ($candidate_chunk as $candidate) {
    $nid = $candidate["nid"];
    $final_vid = $candidate["final_vid"];
    $nids[] = $nid;
    $final_vids[$final_vid] = $final_vid;
    $reports[$nid] = [
      "nid" => $nid,
      "final_vid" => $final_vid,
      "classify_vid" => NULL,
      "updated_fields" => [],
    ];
  }

  $classify_vids = [];
  if ($has_progress_table && $nids !== []) {
    foreach ($database->query("
      SELECT
        entity_id AS nid,
        entity_revision_id AS classify_vid,
        updated_fields AS updated_fields
      FROM {ocha_content_classification_progress}
      WHERE entity_type_id = :entity_type_id
        AND entity_bundle = :entity_bundle
        AND status = :status
        AND entity_id IN (:nids[])
    ", [
      ":entity_type_id" => "node",
      ":entity_bundle" => "report",
      ":status" => "completed",
      ":nids[]" => $nids,
    ])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
      $nid = (int) $row["nid"];
      if (!isset($reports[$nid])) {
        continue;
      }
      $classify_vid = (int) $row["classify_vid"];
      $decoded = json_decode((string) $row["updated_fields"], TRUE);
      $updated_fields = is_array($decoded) ? $decoded : [];
      $reports[$nid]["classify_vid"] = $classify_vid;
      $reports[$nid]["updated_fields"] = $updated_fields;
      $classify_vids[$classify_vid] = $classify_vid;
    }
  }

  $all_vids = array_values($final_vids + $classify_vids);
  $by_vid = [];
  foreach ($all_vids as $vid) {
    $by_vid[$vid] = $empty_snap($vid);
  }

  if ($all_vids !== []) {
    foreach ($database->query("
      SELECT vid, nid, title, moderation_status
      FROM {node_field_revision}
      WHERE vid IN (:vids[])
        AND default_langcode = 1
    ", [":vids[]" => $all_vids])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
      $vid = (int) $row["vid"];
      $by_vid[$vid]["vid"] = $vid;
      $by_vid[$vid]["nid"] = (int) $row["nid"];
      $by_vid[$vid]["title"] = (string) ($row["title"] ?? "");
      $by_vid[$vid]["moderation_status"] = (string) ($row["moderation_status"] ?? "");
    }

    foreach ($database->query("
      SELECT vid, nid, revision_timestamp, revision_uid
      FROM {node_revision}
      WHERE vid IN (:vids[])
    ", [":vids[]" => $all_vids])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
      $vid = (int) $row["vid"];
      $by_vid[$vid]["revision_timestamp"] = $row["revision_timestamp"] === NULL ? NULL : (int) $row["revision_timestamp"];
      $by_vid[$vid]["revision_uid"] = (int) ($row["revision_uid"] ?? 0);
      if (empty($by_vid[$vid]["nid"])) {
        $by_vid[$vid]["nid"] = (int) $row["nid"];
      }
    }

    foreach ($database->query("
      SELECT revision_id, field_content_format_target_id AS tid
      FROM {node_revision__field_content_format}
      WHERE revision_id IN (:vids[])
        AND deleted = 0
        AND delta = 0
    ", [":vids[]" => $all_vids])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
      $vid = (int) $row["revision_id"];
      $tid = (int) $row["tid"];
      $by_vid[$vid]["format_tid"] = $tid;
      $by_vid[$vid]["format_name"] = $term_label($tid);
    }

    foreach ($database->query("
      SELECT revision_id, field_language_target_id AS tid
      FROM {node_revision__field_language}
      WHERE revision_id IN (:vids[])
        AND deleted = 0
        AND delta = 0
    ", [":vids[]" => $all_vids])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
      $vid = (int) $row["revision_id"];
      $tid = (int) $row["tid"];
      $by_vid[$vid]["language_tid"] = $tid;
      $by_vid[$vid]["language_name"] = $term_label($tid);
    }

    foreach ($database->query("
      SELECT revision_id, field_source_target_id AS tid
      FROM {node_revision__field_source}
      WHERE revision_id IN (:vids[])
        AND deleted = 0
        AND delta = 0
    ", [":vids[]" => $all_vids])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
      $vid = (int) $row["revision_id"];
      $tid = (int) $row["tid"];
      $by_vid[$vid]["source_tid"] = $tid;
      $shortname = trim((string) ($source_shortnames[$tid] ?? ""));
      if ($shortname === "") {
        $shortname = $term_label($tid);
      }
      $by_vid[$vid]["source_shortname"] = $shortname;
      $type_tid = isset($source_type_tids[$tid]) ? (int) $source_type_tids[$tid] : 0;
      $by_vid[$vid]["source_type"] = $type_tid > 0 ? $term_label($type_tid) : "";
    }

    foreach ($database->query("
      SELECT
        revision_id,
        field_file_uuid AS item_uuid,
        field_file_file_uuid AS file_uuid,
        field_file_file_name AS file_name,
        field_file_page_count AS page_count
      FROM {node_revision__field_file}
      WHERE revision_id IN (:vids[])
        AND deleted = 0
        AND delta = 0
    ", [":vids[]" => $all_vids])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
      $vid = (int) $row["revision_id"];
      $file_uuid = trim((string) ($row["file_uuid"] ?? ""));
      $by_vid[$vid]["has_file"] = $file_uuid !== "";
      $by_vid[$vid]["file_uuid"] = $file_uuid;
      $by_vid[$vid]["file_item_uuid"] = trim((string) ($row["item_uuid"] ?? ""));
      $by_vid[$vid]["file_name"] = (string) ($row["file_name"] ?? "");
      $by_vid[$vid]["page_count"] = $row["page_count"] === NULL ? NULL : (int) $row["page_count"];
    }

    // Bodies only for revisions without a file (exported body is empty otherwise).
    $body_vids = [];
    foreach ($by_vid as $vid => $snap) {
      if (empty($snap["has_file"])) {
        $body_vids[] = $vid;
      }
    }
    if ($body_vids !== []) {
      foreach ($database->query("
        SELECT revision_id, body_value
        FROM {node_revision__body}
        WHERE revision_id IN (:vids[])
          AND deleted = 0
          AND delta = 0
      ", [":vids[]" => $body_vids])?->fetchAll(FetchAs::Associative) ?? [] as $row) {
        $by_vid[(int) $row["revision_id"]]["body"] = (string) $row["body_value"];
      }
    }

    $vids_with_file = [];
    foreach ($by_vid as $vid => $snap) {
      if (!empty($snap["has_file"])) {
        $vids_with_file[] = $vid;
      }
    }

    foreach (array_chunk($vids_with_file, $file_batch) as $file_chunk) {
      foreach ($file_chunk as $vid) {
        /** @var \Drupal\node\NodeInterface|null $revision */
        $revision = $storage->loadRevision($vid);
        if ($revision === NULL || !$revision->hasField("field_file") || $revision->get("field_file")->isEmpty()) {
          $file_url_fail++;
          continue;
        }
        $item = $revision->get("field_file")->first();
        if (!$item instanceof ReliefWebFile) {
          $file_url_fail++;
          continue;
        }
        $url = $item->getFileUrl();
        if ($url instanceof Url) {
          $by_vid[$vid]["file_url"] = $url->setAbsolute()->toString();
          $file_url_ok++;
        }
        else {
          $item_uuid = $by_vid[$vid]["file_item_uuid"];
          $name = $by_vid[$vid]["file_name"];
          if ($item_uuid !== "" && $name !== "") {
            $dir = ReliefWebFile::getFileDirectory(FALSE);
            $by_vid[$vid]["file_url"] = Url::fromUri(
              "base:/" . $dir . "/" . $item_uuid . "/" . rawurldecode($name)
            )->setAbsolute()->toString();
            $file_url_ok++;
          }
          else {
            $file_url_fail++;
          }
        }
      }
      $storage->resetCache();
    }
  }

  foreach ($reports as $nid => $report) {
    $final_vid = $report["final_vid"];
    $classify_vid = $report["classify_vid"];
    $snap_final = isset($by_vid[$final_vid]) ? $by_vid[$final_vid] : NULL;
    if ($snap_final !== NULL) {
      $snap_final["nid"] = $nid;
    }

    if ($classify_vid === NULL) {
      // The completed classification was removed after the nids were selected.
      $skipped_count++;
      continue;
    }
    $classified_count++;
    $snap_classify = isset($by_vid[$classify_vid]) ? $by_vid[$classify_vid] : NULL;

    $row = ["classified" => "1"];
    $row += $snapshot_final($snap_final);
    $row += $snapshot_classify($snap_classify, $report["updated_fields"]);

    $encoded = json_encode($row, $json_flags);
    if ($encoded === FALSE) {
      echo "Failed to encode JSON for nid {$nid}\n";
      continue;
    }
    fwrite($out_fh, $encoded . "\n");
    $written++;
  }

  unset($by_vid, $reports, $nids, $final_vids, $classify_vids, $all_vids, $body_vids, $vids_with_file, $candidate_chunk);
  echo "Batch {$batch_num}/{$batch_count}: written {$written}/{$total}\n";
}

fclose($out_fh);

$absolute_url = \Drupal::service("file_url_generator")->generateAbsoluteString($uri);

echo "\n";
echo "Export complete\n";
echo str_repeat("=", 72) . "\n";
echo "Rows written: {$written}\n";
echo "Classified: {$classified_count}\n";
echo "Skipped (classification no longer completed): {$skipped_count}\n";
echo "File URLs resolved: {$file_url_ok}  failed: {$file_url_fail}\n";
echo "URI: {$uri}\n";
echo "Path: {$filepath}\n";
echo "URL: {$absolute_url}\n";
