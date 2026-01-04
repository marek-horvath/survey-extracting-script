"""
analyzer4.py

This script performs an extended analysis of a BibTeX collection with both
included and excluded research entries.  It is a successor to
``bib_analyzer_extended.py`` with additional functionality:

* When summarising dataset sources and learning models, categories that
  occur fewer than two times are merged into a generic ``Other`` bucket.
* Various flavours of neural networks (e.g., LSTM, GRU, CNN, Code2Vec,
  Graph Neural Network, etc.) are consolidated under the umbrella label
  ``Neural Network`` for the high‑level summary.  Other well‑known model
  families (Random Forest, SVM, KNN, etc.) remain distinct.
* The script computes several experimental cross‑analyses, including
  distributions of the number of research questions per paper, a
  cross‑tabulation of authorship tasks versus feature types, and a
  distribution of dataset categories across authorship tasks.  These
  additional statistics may provide insights into trends in the
  literature.

Usage::

    python analyzer4.py [path_to_bib_file]

If no path is supplied, the script defaults to ``articles.bib`` in the
current working directory.  The output is written to
``bib_analysis_analyzer4_summary.txt`` and also printed to standard
output.

The parser and normalisation routines were adapted from earlier analyser
scripts in this project.  See ``bib_analyzer_extended.py`` for further
background.
"""

import re
import sys
from pathlib import Path
from collections import Counter, defaultdict


def parse_bib_file(bib_path: Path):
    """Parse a .bib file into a list of entry dictionaries.

    Each entry begins with an ``@`` and continues until the next ``@``.
    Key/value lines use either ``:`` or ``=`` as a separator.  Values
    enclosed in braces or quotes retain internal newlines.  Comments and
    blank lines are ignored.  Keys are lowercased.
    """
    entries = []
    current = {}
    with bib_path.open("r", encoding="utf-8", errors="ignore") as fh:
        entry_type = None
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            # detect start of a new BibTeX entry and capture its type (e.g. article, inproceedings)
            if stripped.startswith("@"):  # start of new entry
                # if we already have a current record, finalise it
                if current:
                    entries.append(current)
                    current = {}
                # extract the entry type from the line: everything after '@' up to '{'
                try:
                    # e.g., "@article{" or "@inproceedings{" -> type = "article"
                    etype = stripped[1:].split("{", 1)[0].strip().lower()
                except Exception:
                    etype = "unknown"
                entry_type = etype
                # initialize new current record with entry_type
                current = {"entry_type": entry_type}
                continue
            if stripped.startswith("%"):
                continue  # skip LaTeX/BibTeX comments
            # find earliest separator between ':' and '='
            colon_pos = stripped.find(":")
            eq_pos = stripped.find("=")
            if colon_pos != -1 and (eq_pos == -1 or colon_pos < eq_pos):
                key, val = stripped.split(":", 1)
            elif eq_pos != -1:
                key, val = stripped.split("=", 1)
            else:
                continue
            key = key.strip().lower()
            val = val.strip().rstrip(",")
            # remove enclosing braces or quotes
            if val.startswith("{") and val.endswith("}"):
                val = val[1:-1].strip()
            elif val.startswith('"') and val.endswith('"'):
                val = val[1:-1].strip()
            current[key] = val
        if current:
            entries.append(current)
    return entries


def parse_note_fields(note_val: str):
    """Extract structured information from the ``note`` field.

    The note field may embed key/value pairs separated by ``:``.  If
    ``EXCLUDE`` appears at the start of the note, ``inclusionstatus`` is
    set accordingly.  Keys are lowercased in the returned dictionary.
    """
    result = {}
    if not note_val:
        return result
    lines = [ln.strip() for ln in note_val.splitlines() if ln.strip()]
    if not lines:
        return result
    first = lines[0]
    # handle exclude markers such as '2EXCLUDE'
    low = first.lower()
    if low.endswith("exclude") or low == "exclude" or low.startswith("2exclude"):
        result["inclusionstatus"] = "EXCLUDE"
        if ":" not in first:
            lines = lines[1:]
    for ln in lines:
        if ":" in ln:
            k, v = ln.split(":", 1)
            result[k.strip().lower()] = v.strip()
    return result


def normalize_rq(rq_str: str):
    """Normalize the research question string into a list like ['RQ1', 'RQ2'].

    Numeric tokens without the ``RQ`` prefix are prefixed automatically.
    Non‑numeric tokens are uppercased.
    """
    if not rq_str:
        return []
    tokens = re.split(r"[\s,;/]+", rq_str)
    result = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        if not tok.lower().startswith("rq"):
            if tok.isdigit():
                tok = f"RQ{tok}"
            else:
                tok = tok.upper()
        match = re.match(r"rq(\d+)", tok, re.I)
        if match:
            result.append(f"RQ{match.group(1)}")
        else:
            result.append(tok.upper())
    return result


def normalize_feature_types(ft_str: str):
    """Normalize the feature type string into a list of canonical types."""
    if not ft_str:
        return []
    parts = re.split(r",|/|;|\band\b", ft_str, flags=re.I)
    result = []
    for part in parts:
        p = part.strip().lower().strip('()')
        if not p or p in {"and", "or", "&"}:
            continue
        if p.startswith("stylistic"):
            result.append("stylistic")
        elif p.startswith("stylometric"):
            result.append("stylometric")
        elif p.startswith("hybrid"):
            result.append("hybrid")
        elif p.startswith("byte-level") or p.startswith("scap"):
            result.append("byte-level n-gram profiles")
        elif p.startswith("behavioral"):
            result.append("behavioral")
        else:
            result.append(p)
    return result


def normalize_authorship_task(task_str: str):
    """Normalize authorship task descriptions to canonical categories."""
    if not task_str:
        return []
    task = task_str.strip().lower()
    if "verification" in task and "attribution" in task:
        return ["attribution and verification"]
    elif "verification" in task:
        return ["verification"]
    elif "attribution" in task:
        return ["attribution"]
    else:
        return [task]


def normalize_learning_models(model_str: str):
    """Normalize a learning model string into a list of canonical names.

    This function splits a model string on commas, semicolons, slashes and
    the word ``and``.  It applies a mapping of synonyms to common names.
    The goal is to reduce spelling variations and group equivalent
    descriptions.  Note that final grouping into ``Other`` and
    consolidation of neural networks occurs later in the summarisation
    stage.
    """
    if not model_str:
        return []
    parts = re.split(r"[,/;]|\band\b", model_str, flags=re.I)
    normalized = []
    # mapping of lower‑cased substrings to canonical names
    alias_map = {
        "random forest": "Random Forest",
        "rf": "Random Forest",
        "rfc": "Random Forest",
        "random fores": "Random Forest",
        "svm": "SVM",
        "linear svm": "SVM",
        "support vector machine": "SVM",
        "support vector machines": "SVM",
        "svc": "SVM",
        "ann": "Neural Network",
        "neural network": "Neural Network",
        "neural networks": "Neural Network",
        "nn": "Neural Network",
        "fully connected nn": "Neural Network",
        # treat DNN (deep neural network) as deep learning rather than a general 'Neural Network'
        "dnn": "Deep Learning",
        # map specific feed‑forward variants to their own category rather than the generic 'Neural Network'
        "feedforward duplicated resolver neural network": "Feed-forward Neural Network",
        "feed-forward duplicated resolver neural network": "Feed-forward Neural Network",
        "feedforward neural network": "Feed-forward Neural Network",
        "feed-forward neural network": "Feed-forward Neural Network",
        "srfnn": "Feed-forward Neural Network",
        # Code2Vec and Code2Seq variants – treat separately
        "code2vec neural network": "Code2Vec Neural Network",
        "code2vec-based neural classifier": "Code2Vec Neural Network",
        "code2vec based neural classifier": "Code2Vec Neural Network",
        "code2seq-based architectures": "Code2Seq",
        "code2seq based architectures": "Code2Seq",
        # Neural network family – keep variants distinct where appropriate
        "lstm": "LSTM",
        "bilstm": "BiLSTM",
        "gru": "GRU",
        "rnn": "RNN",
        "siamese rnn": "Siamese RNN",
        "siamese neural network": "Siamese Neural Network",
        "cnn": "CNN",
        "gru+cnn": "GRU + CNN",
        "graph neural network": "Graph Neural Network",
        "gcn": "Graph Neural Network",
        "gat": "Graph Neural Network",
        "gin": "Graph Neural Network",
        "graphsage": "Graph Neural Network",
        # Deep learning variants map to Deep Learning
        "pbnn": "Deep Learning",
        "dl-cais": "Deep Learning",
        "deep learning": "Deep Learning",
        "metric learning": "Metric Learning",
        "contrastive metric learning": "Metric Learning",
        "attentionnn": "Attention-based Neural Network",
        # Similarity‑based neural network synonyms map to a common label
        "similarity-based nn": "Similarity-based Neural Network",
        "similarity based nn": "Similarity-based Neural Network",
        "simnn": "Similarity-based Neural Network",
        "bert": "BERT",
        "codebert": "CodeBERT",
        "transformer-based llm": "Transformer",
        "transformer": "Transformer",
        "fasttext": "FastText",
        "decision tree": "Decision Tree",
        "dt": "Decision Tree",
        "lda": "LDA",
        "lightgbm": "Gradient Boosting",
        "xgboost": "Gradient Boosting",
        "gradient boosting": "Gradient Boosting",
        "gaussian naive bayes": "Naive Bayes",
        "naive bayes": "Naive Bayes",
        "nb": "Naive Bayes",
        "naïve bayes": "Naive Bayes",
        "bayesian optimalization": "Bayesian Optimization",
        "cng": "Statistical Method",
        "cng with spi": "Statistical Method",
        "stat": "Statistical Method",
        "statistical analysis": "Statistical Method",
        "statistical analysis (pearson correlation": "Statistical Method",
        "statistical analysis (pearson correlation," : "Statistical Method",
        "statistical method": "Statistical Method",
        "mann–whitney u-test": "Statistical Method",
        "mann-whitney u-test": "Statistical Method",
        "information retrieval": "Information Retrieval",
        "okapi bm25": "Information Retrieval",
        "spi": "Information Retrieval",
        "k-means": "K-Means",
        "kmeans": "K-Means",
        "k-nn": "KNN",
        "knn": "KNN",
        "knn baselines": "KNN",
        "knn baseline": "KNN",
        "linear regression": "Statistical Method",
        "pearson correlation": "Statistical Method",
        "narn": "NARN",
        "anrd": "Statistical Method",
        "rnn-rfc": "RNN + Random Forest",
        "rnn + random forest": "RNN + Random Forest",
        "fdr": "Feed-forward Neural Network",
        "gru + cnn": "GRU + CNN",
        "siamese neural network; random forest, decision tree, knn baselines": "Neural Network",
        # SCAP and simplified profile intersection variants
        "scap": "SCAP",
        "scap + simplified profile intersection": "SCAP",
        # Graph neural network explainability variants
        "graphsagem gnnexplainer": "Graph Neural Network",
        "gnnexplainer": "Explainability Module",
        "pgexplainer": "Explainability Module",
        "cfgexplainer": "Explainability Module",
        "gnn": "Graph Neural Network",
        # Logistic regression synonyms
        "logistic regression": "Logistic Regression",
        "lr": "Logistic Regression",
        # Unsupervised clustering variants
        "unsupervised (evidence accumulation clustering with hierarchical linkage": "Unsupervised Clustering",
        "nuance for ensemble clustering": "Unsupervised Clustering",
        "nuance": "Unsupervised Clustering",
        # fallback for unknown entries
    }
    for part in parts:
        p = part.strip().lower().strip('().')
        if not p:
            continue
        canonical = alias_map.get(p)
        if canonical:
            normalized.append(canonical)
        else:
            # Capitalise each word as a fallback
            normalized.append(" ".join(w.capitalize() for w in p.split()))
    return normalized


def count_dataset_categories(ds_str: str):
    """Classify dataset sources into GCJ, GitHub and Other.

    Returns a tuple of booleans (gcj, github, other).
    """
    if not ds_str:
        return (False, False, False)
    s = ds_str.lower()
    gcj = any(k in s for k in ["gcj", "google code jam", "code jam", "googlecodejam"])
    github = any(k in s for k in ["github", "git hub", "git-hub"])
    other = not gcj and not github
    return (gcj, github, other)


def main():
    # Determine the BibTeX path from arguments or default to articles.bib
    if len(sys.argv) > 1:
        bib_path = Path(sys.argv[1])
    else:
        bib_path = Path("articles.bib")
    if not bib_path.exists():
        print(f"Error: file '{bib_path}' not found.")
        sys.exit(1)
    entries = parse_bib_file(bib_path)
    included = []
    excluded = []
    for rec in entries:
        note_fields = parse_note_fields(rec.get("note", ""))
        combined = rec.copy()
        combined.update(note_fields)
        status = combined.get("inclusionstatus")
        if status and status.upper() == "INCLUDE":
            included.append(combined)
        elif status and status.upper() == "EXCLUDE":
            excluded.append(combined)
        else:
            # no explicit status – include if no reason provided, else exclude
            if combined.get("reason"):
                excluded.append(combined)
            else:
                included.append(combined)
    # Counters for included entries
    rq_counter = Counter()
    task_counter = Counter()
    feature_counter = Counter()
    model_counter = Counter()
    dataset_counts = Counter({"GCJ": 0, "GitHub": 0, "Other": 0})
    evaluation_counter = Counter()
    dataset_source_counter = Counter()
    # Additional data structures
    rq_per_paper_counter = Counter()  # number of RQs per record
    models_per_paper_counter = Counter()  # number of learning models per record
    task_feature_matrix = defaultdict(int)  # (task, feature) -> count
    task_dataset_matrix = defaultdict(int)  # (task, dataset_category) -> count

    # New counters for extended analyses
    year_counter = Counter()  # distribution of papers per year (included)
    entry_type_counter = Counter()  # distribution of entry types (journal vs conference vs other)
    journal_counter = Counter()  # top journals/booktitles for included
    unique_authors = set()  # set of all unique authors (included)
    author_counter = Counter()  # count of papers per author (included)
    team_size_counter = Counter()  # distribution of team sizes (1, 2, 3, 4+)
    tool_paper_count = 0  # count of papers mentioning tool/framework/system
    explainability_count = 0  # count of papers mentioning explainability/interpretability/SHAP/LIME
    programming_lang_counter = Counter()  # count of programming language categories
    code_representation_counter = Counter()  # count of code representation usage
    top_keywords_counter = Counter()  # aggregated keywords across papers
    overlap_counter = Counter()  # distribution of title/abstract keyword overlap sizes
    # Process included records
    for rec in included:
        # Research questions
        rq_list = normalize_rq(rec.get("rq", rec.get("research question", "")))
        rq_counter.update(rq_list)
        rq_per_paper_counter[len(rq_list)] += 1
        # Authorship tasks
        tasks = normalize_authorship_task(rec.get("authorshiptask", rec.get("authorship task", "")))
        for t in tasks:
            task_counter[t] += 1
        # Feature types
        features = normalize_feature_types(rec.get("featuretype", rec.get("feature type", "")))
        feature_counter.update(features)
        # Learning models
        models = normalize_learning_models(rec.get("learningmodel", rec.get("learning model", "")))
        model_counter.update(models)
        # Count number of distinct models used in this record
        if models:
            unique_models = set(models)
            models_per_paper_counter[len(unique_models)] += 1
        # Dataset categories (GCJ, GitHub, Other)
        gcj, github, other = count_dataset_categories(rec.get("datasetsource", rec.get("dataset source", "")))
        if gcj:
            dataset_counts["GCJ"] += 1
        if github:
            dataset_counts["GitHub"] += 1
        if other:
            dataset_counts["Other"] += 1
        # Individual dataset source counts
        ds_raw = rec.get("datasetsource", rec.get("dataset source", ""))
        if ds_raw:
            parts = re.split(r",|/|;|\band\b", ds_raw, flags=re.I)
            for part in parts:
                ds = part.strip().lower()
                if not ds:
                    continue
                if any(k in ds for k in ["gcj", "google code jam", "code jam", "googlecodejam"]):
                    dataset_source_counter["GCJ"] += 1
                    for t in tasks:
                        task_dataset_matrix[(t, "GCJ")] += 1
                elif any(k in ds for k in ["github", "git hub", "git-hub"]):
                    dataset_source_counter["GitHub"] += 1
                    for t in tasks:
                        task_dataset_matrix[(t, "GitHub")] += 1
                else:
                    dataset_source_counter[ds] += 1
                    for t in tasks:
                        task_dataset_matrix[(t, ds)] += 1
        # Evaluation method analysis
        eval_method = rec.get("evaluationmethod", rec.get("evaluation method", ""))
        if eval_method:
            e = eval_method.lower()
            # mapping of keywords to categories
            eval_map = {
                "cross-validation": "cross-validation",
                "cross validation": "cross-validation",
                "k-fold": "cross-validation",
                "fold": "cross-validation",
                "cv": "cross-validation",
                "hold-out": "hold-out",
                "hold out": "hold-out",
                "train-test": "hold-out",
                "test set": "hold-out",
                "random split": "hold-out",
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1-score",
                "f1-score": "f1-score",
                "f1 score": "f1-score",
                "mcc": "mcc",
                "auc": "auc",
                "auroc": "auc",
                "misidentification": "misidentification rate",
                "confidence drop": "confidence drop",
                "success rate": "success rate",
                "overfit ratio": "overfit ratio",
                "training time": "training time",
                "execution time": "execution time",
            }
            found = False
            for kw, cat in eval_map.items():
                if kw in e:
                    evaluation_counter[cat] += 1
                    found = True
            if not found:
                evaluation_counter["other"] += 1
        # Cross‑tabulate tasks and feature types
        for t in tasks:
            for ft in features:
                task_feature_matrix[(t, ft)] += 1

        # Extended analyses for included papers
        # 1. Paper year distribution
        year_str = rec.get("year", "").strip()
        if year_str:
            # attempt to parse year as int; if fails, treat as string
            try:
                year_val = int(year_str[:4])  # take first 4 digits
            except Exception:
                # fallback: use the raw string
                year_val = year_str
            year_counter[year_val] += 1
        # 2. Entry type classification (journal vs conference vs other)
        entry_type = rec.get("entry_type", "").lower()
        # Map entry types to categories
        if entry_type == "article":
            entry_type_counter["journal"] += 1
        elif entry_type in {"inproceedings", "incollection", "conference", "proceedings"}:
            entry_type_counter["conference"] += 1
        else:
            entry_type_counter["other"] += 1
        # 3. Top journals/booktitles
        journal_name = rec.get("journal") or rec.get("booktitle") or rec.get("book title")
        if journal_name:
            jkey = journal_name.strip().lower()
            journal_counter[jkey] += 1
        # 4. Author statistics
        author_field = rec.get("author", "")
        # Split authors on ' and ', handling comma-separated names as well
        authors = [a.strip() for a in re.split(r"\band\b", author_field, flags=re.I) if a.strip()] if author_field else []
        # Update unique authors and author counts
        for auth in authors:
            # normalise by removing trailing periods and extra spaces
            norm_auth = auth.strip().rstrip('.')
            unique_authors.add(norm_auth)
            author_counter[norm_auth] += 1
        # Update team size distribution
        team_size = len(authors)
        if team_size <= 3:
            team_size_counter[team_size] += 1
        else:
            team_size_counter["4+"] += 1
        # 5. Tool / framework / system mentions
        # Check in title, abstract and keywords fields
        text_fields = " ".join([
            rec.get("title", ""),
            rec.get("abstract", ""),
            rec.get("keywords", rec.get("keyword", ""))
        ]).lower()
        if any(term in text_fields for term in ["tool", "framework", "frameworks", "system", "systems"]):
            tool_paper_count += 1
        # 6. Explainability / interpretability mentions
        if any(term in text_fields for term in ["explainability", "interpretability", "explainable", "interpretable", "shap", "lime"]):
            explainability_count += 1
        # 7. Programming language occurrence
        languages_found = set()
        # Examine dataset source, keywords and abstract for language indicators
        ds_lower = (rec.get("datasetsource", rec.get("dataset source", "")).lower())
        # Include additional fields for language detection
        possible_lang_fields = ds_lower + " " + text_fields
        # Check for presence of specific languages
        if any(lang in possible_lang_fields for lang in ["c++", "cpp"]):
            languages_found.add("C++")
        # Check for C but avoid C++ and C#
        # Identify ' C ' (space-delimited) or ' c ' with language descriptors
        # Avoid false positives like 'code'
        # Use regex to detect ' C ' or start
        if re.search(r"\bC(\s|\b|lang)", possible_lang_fields) and not languages_found:
            languages_found.add("C")
        if "java" in possible_lang_fields:
            languages_found.add("Java")
        if "python" in possible_lang_fields:
            languages_found.add("Python")
        # Determine language category
        if len(languages_found) > 1:
            programming_lang_counter["mixed"] += 1
        elif len(languages_found) == 1:
            lang_cat = next(iter(languages_found))
            programming_lang_counter[lang_cat] += 1
        else:
            programming_lang_counter["unspecified"] += 1
        # 8. Code representation occurrence
        # Check for AST, CST, CFG, PDG, tokens, embeddings in abstract or keywords
        rep_candidates = {
            "ast": "AST",
            "cst": "CST",
            "cfg": "CFG",
            "pdg": "PDG",
            "token": "tokens",
            "tokens": "tokens",
            "embedding": "embeddings",
            "embeddings": "embeddings",
        }
        reps_found = set()
        for key, rep in rep_candidates.items():
            if key in text_fields:
                reps_found.add(rep)
        for rep in reps_found:
            code_representation_counter[rep] += 1
        # 9. Aggregate top keywords
        kw_field = rec.get("keywords", rec.get("keyword", ""))
        if kw_field:
            kws = [k.strip().lower() for k in re.split(r",|;", kw_field) if k.strip()]
            top_keywords_counter.update(kws)
        # 10. Overlap between title keywords and abstract keywords
        title_words = set()
        abstract_words = set()
        # Basic tokenization: split on non-word characters and filter stopwords
        stopwords = {
            "the", "and", "of", "in", "to", "a", "for", "on", "with", "as",
            "an", "by", "at", "is", "are", "be", "this", "that", "these", "those", "from",
            "into", "using", "via", "via", "use", "using", "through", "under", "over"
        }
        # Title words
        title_text = rec.get("title", "").lower()
        for word in re.split(r"\W+", title_text):
            if word and word not in stopwords:
                title_words.add(word)
        # Abstract words
        abstract_text = rec.get("abstract", "").lower()
        for word in re.split(r"\W+", abstract_text):
            if word and word not in stopwords:
                abstract_words.add(word)
        # Compute intersection size
        if title_words and abstract_words:
            overlap_size = len(title_words.intersection(abstract_words))
            overlap_counter[overlap_size] += 1
    # Counters for excluded records
    exclusion_reason_counter = Counter()
    for rec in excluded:
        reason = rec.get("reason", rec.get("reasons", "")).strip()
        if reason:
            cleaned_reason = reason.rstrip('}').strip()
            exclusion_reason_counter[cleaned_reason] += 1
    # Build summary lines
    lines = []
    lines.append(f"Total records parsed: {len(entries)}")
    lines.append(f"Included records: {len(included)}")
    lines.append(f"Excluded records: {len(excluded)}\n")
    # Research question distribution
    lines.append("Research Question frequency (included):")
    for rq, count in sorted(rq_counter.items(), key=lambda x: int(re.sub(r"\D", "", x[0]) or 0)):
        lines.append(f"  {rq}: {count}")
    # We omit the per‑paper RQ distribution to reduce clutter in the summary.
    # Authorship task distribution
    lines.append("\nAuthorship task distribution (included):")
    for task, count in task_counter.most_common():
        lines.append(f"  {task}: {count}")
    # Feature type distribution
    lines.append("\nFeature type distribution (included):")
    for ft, count in feature_counter.most_common():
        lines.append(f"  {ft}: {count}")
    # Build learning model distribution with neural network categories aggregated
    # We first identify all neural network–based categories.  These will be counted
    # together under the umbrella label "Neural network-based" and not shown
    # individually.  Remaining categories with counts below the threshold are
    # grouped into an "Other" bucket.  The aggregated labels for "Other" are
    # recorded for transparency.
    threshold_rare = 3  # categories with fewer than this count are merged into 'Other'
    neural_based_categories = {
        "Neural Network", "Deep Learning", "CNN", "RNN", "LSTM", "BiLSTM", "GRU",
        "Feed-forward Neural Network", "Code2Vec Neural Network", "Code2Seq",
        "Attention-based Neural Network", "Similarity-based Neural Network", "Metric Learning",
        "NARN", "RNN + Random Forest", "GRU + CNN", "Siamese RNN", "Siamese Neural Network"
    }
    # Compute the total count for neural network categories
    neural_total = 0
    non_neural_counts = {}
    for model_name, count in model_counter.items():
        if model_name in neural_based_categories:
            neural_total += count
        else:
            non_neural_counts[model_name] = count
    # Now group the non-neural categories by frequency threshold
    aggregated_count = 0
    aggregated_labels = []
    final_model_counts = {}
    for model, count in non_neural_counts.items():
        if count >= threshold_rare:
            final_model_counts[model] = count
        else:
            aggregated_count += count
            aggregated_labels.append(model)
    # Insert the aggregated neural network total if present
    if neural_total > 0:
        final_model_counts["Neural network-based"] = neural_total
    # Add the 'Other' category for rarely occurring models
    if aggregated_count > 0:
        final_model_counts["Other"] = aggregated_count
    # Write out learning model distribution
    lines.append("\nLearning model distribution (included):")
    # For readability, list all categories except 'Other' sorted by descending count.  Then append 'Other'
    for model, count in sorted(
        [(k, v) for k, v in final_model_counts.items() if k not in {"Other"}],
        key=lambda x: x[1], reverse=True
    ):
        lines.append(f"  {model}: {count}")
    # Append 'Other' with its aggregated labels
    if "Other" in final_model_counts:
        other_count = final_model_counts["Other"]
        if aggregated_labels:
            labels_str = ", ".join(sorted(aggregated_labels))
            lines.append(f"  Other: {other_count} (includes: {labels_str})")
        else:
            lines.append(f"  Other: {other_count}")
    # Dataset categories counts (GCJ, GitHub, Other)
    lines.append("\nDataset source categories (included):")
    for category, count in dataset_counts.items():
        lines.append(f"  {category}: {count}")
    # Merge rarely used dataset sources into 'other'
    threshold_dataset = 2
    merged_dataset_sources = Counter()
    for ds, count in dataset_source_counter.items():
        # normalise GitHub capitalisation
        key = "GitHub" if ds.lower() == "github" else ds
        if count < threshold_dataset and key not in {"GCJ", "GitHub"}:
            merged_dataset_sources["other"] += count
        else:
            merged_dataset_sources[key] += count
    # We omit the detailed list of dataset sources beyond GCJ/GitHub/Other.
    # Evaluation method distribution: group categories with low counts into 'other'
    threshold_eval = 3
    eval_final_counts = {}
    eval_aggregated_count = 0
    eval_aggregated_labels = []
    for method, count in evaluation_counter.items():
        if count >= threshold_eval and method != "other":
            eval_final_counts[method] = count
        else:
            eval_aggregated_count += count
            # record label unless it's the existing 'other'
            if method != "other":
                eval_aggregated_labels.append(method)
    if eval_aggregated_count > 0:
        eval_final_counts["other"] = eval_aggregated_count
    lines.append("\nEvaluation method distribution (included):")
    # List non-'other' methods sorted by descending count, then append the 'other' bucket
    other_eval_count = eval_final_counts.get("other", 0)
    methods_to_show = {k: v for k, v in eval_final_counts.items() if k != "other"}
    for method, count in sorted(methods_to_show.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"  {method}: {count}")
    if other_eval_count > 0:
        if eval_aggregated_labels:
            labels_str = ", ".join(sorted(eval_aggregated_labels))
            lines.append(f"  other: {other_eval_count} (includes: {labels_str})")
        else:
            lines.append(f"  other: {other_eval_count}")
    # We no longer output the separate neural network total or model family distribution, since
    # neural models are aggregated in the main learning model distribution above and
    # families would largely mirror that aggregation.
    # Exclusion reasons
    if exclusion_reason_counter:
        lines.append("\nExclusion reasons distribution:")
        for reason, count in exclusion_reason_counter.most_common():
            lines.append(f"  {reason}: {count}")
    # Add distribution of number of learning models per paper
    if models_per_paper_counter:
        lines.append("\nLearning models per paper distribution (included):")
        for num_models, count in sorted(models_per_paper_counter.items()):
            lines.append(f"  {num_models} model{'s' if num_models != 1 else ''}: {count}")

    # Append extended analyses
    # Papers per year
    if year_counter:
        lines.append("\nPapers per year (included):")
        for y, cnt in sorted(year_counter.items()):
            lines.append(f"  {y}: {cnt}")
    # Journal vs conference vs other ratio
    if entry_type_counter:
        lines.append("\nJournal vs Conference vs Other (included):")
        for cat, cnt in entry_type_counter.items():
            lines.append(f"  {cat}: {cnt}")
    # Top journals/booktitles
    if journal_counter:
        lines.append("\nTop journals/booktitles by number of included papers:")
        # Show top 10 journals by default
        for jname, cnt in journal_counter.most_common(10):
            lines.append(f"  {jname}: {cnt}")
    # Unique authors and team size
    lines.append("\nNumber of unique authors (included):")
    lines.append(f"  {len(unique_authors)}")
    # Team size distribution
    if team_size_counter:
        lines.append("\nTeam size distribution (included):")
        # Order by team size category; ensure '4+' at end
        for size in [1, 2, 3, "4+"]:
            if size in team_size_counter:
                count_val = team_size_counter[size]
                label = f"{size}" if isinstance(size, int) else size
                lines.append(f"  {label}: {count_val}")
    # Top authors
    if author_counter:
        lines.append("\nTop authors by number of included papers:")
        for author, cnt in author_counter.most_common(10):
            lines.append(f"  {author}: {cnt}")
    # Papers mentioning tool/framework/system
    lines.append("\nPapers mentioning tool/framework/system (included):")
    lines.append(f"  {tool_paper_count}")
    # Papers mentioning explainability/interpretability/SHAP/LIME
    lines.append("\nPapers mentioning explainability/interpretability/SHAP/LIME (included):")
    lines.append(f"  {explainability_count}")
    # Programming language occurrence
    if programming_lang_counter:
        lines.append("\nProgramming language occurrence (included):")
        for lang, cnt in programming_lang_counter.items():
            lines.append(f"  {lang}: {cnt}")
    # Code representation occurrence
    if code_representation_counter:
        lines.append("\nCode representation occurrence (included):")
        for rep, cnt in code_representation_counter.items():
            lines.append(f"  {rep}: {cnt}")
    # Top keywords across included papers
    if top_keywords_counter:
        lines.append("\nTop keywords across included papers:")
        for kw, cnt in top_keywords_counter.most_common(10):
            lines.append(f"  {kw}: {cnt}")
    # Overlap distribution between title and abstract keywords
    if overlap_counter:
        lines.append("\nTitle vs abstract keyword overlap distribution:")
        # Compute average overlap
        total_overlaps = sum(size * cnt for size, cnt in overlap_counter.items())
        total_records = sum(overlap_counter.values())
        avg_overlap = total_overlaps / total_records if total_records else 0
        for size, cnt in sorted(overlap_counter.items()):
            lines.append(f"  {size} overlapping words: {cnt}")
        lines.append(f"  Average overlapping words per paper: {avg_overlap:.2f}")
    # Omit experimental cross‑tab analyses (task vs feature type and task vs dataset category)
    # Write summary to file and print
    summary = "\n".join(lines)
    out_path = Path("bib_analysis_analyzer4_summary.txt")
    out_path.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSummary written to {out_path.resolve()}")


if __name__ == "__main__":
    main()