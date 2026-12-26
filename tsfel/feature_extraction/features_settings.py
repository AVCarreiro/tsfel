import json

import numpy as np
import pandas as pd

import tsfel
from tsfel.feature_extraction.features_utils import safe_eval_string


def load_json(json_path):
    """A convenient method that wraps the built-in `json.load`. This method
    might be handy to load customized feature configuration files.

    Parameters
    ----------
    json_path : file-like object, string, or pathlib.Path.
        The json file to read.

    Returns
    -------
    dict
        Data stored in the file.
    """
    with open(json_path) as f:
        out = json.load(f)

    return out


def get_features_by_domain(domain=None, json_path=None):
    """Creates a dictionary with the features settings by domain.

    Parameters
    ----------
    domain : str, list of str, or None, default=None
        Specifies which feature domains to include in the dictionary.
            - 'statistical', 'temporal', 'spectral', 'fractal', 'shape': Includes the corresponding feature domain.
              The features of 'shape' tell when things happen in a window. Use them for windows that are cut around
              an event, such as a heartbeat, and not for windows of a continuous signal.
            - 'all': Includes all available feature domains.
            - list of str: A combination of the above strings, e.g., ['statistical', 'temporal'].
            - None: By default, includes the 'statistical', 'temporal', and 'spectral' domains.
    json_path : string
        Directory of json file. Default: package features.json directory

    Returns
    -------
    Dict
        Dictionary with the features settings
    """

    valid_domains = ["statistical", "temporal", "spectral", "fractal", "shape", "all"]

    if json_path is None:
        json_path = tsfel.__path__[0] + "/feature_extraction/features.json"

        if isinstance(domain, str) and domain not in valid_domains:
            raise ValueError(
                f"Domain {domain} is invalid. Please choose from `statistical`, `temporal`, `spectral`, `fractal`, `shape` or `all`.",
            )
        elif isinstance(domain, list) and not np.all([d in valid_domains for d in domain]):
            raise ValueError(
                "At least one invalid domain was provided. Please choose from `statistical`, `temporal`, `spectral`, `fractal`, `shape` or `all`.",
            )
        elif not isinstance(domain, (str, list)) and domain is not None:
            raise TypeError(
                "The 'domain' argument must be a string or a list of strings.",
            )

    dict_features = load_json(json_path)
    if domain is None:
        return dict_features
    else:
        if domain == "all":
            # Files saved with an older version do not have the newer domains
            domain = [d for d in valid_domains if d in dict_features]

        if isinstance(domain, str):
            domain = [domain]

        d_feat = {}
        for d in domain:
            if d in ("fractal", "shape"):
                for k in dict_features[d]:
                    dict_features[d][k]["use"] = "yes"
            d_feat.update({d: dict_features[d]})
        return d_feat


def get_features_by_tag(tag=None, json_path=None):
    """Creates a dictionary with the features settings by tag.

    Parameters
    ----------
    tag : string
        Available tags: "audio"; "inertial", "ecg"; "eeg"; "emg".
        If tag equals None then, all available features are returned.
    json_path : string
        Directory of json file. Default: package features.json directory

    Returns
    -------
    Dict
        Dictionary with the features settings
    """
    if json_path is None:
        json_path = tsfel.__path__[0] + "/feature_extraction/features.json"

        if tag not in ["audio", "inertial", "ecg", "eeg", "emg", None]:
            raise SystemExit(
                "No valid tag. Choose: audio, inertial, ecg, eeg, emg or None.",
            )
    features_tag = {}
    dict_features = load_json(json_path)
    if tag is None:
        return dict_features
    else:
        for domain in dict_features:
            features_tag[domain] = {}
            for feat in dict_features[domain]:
                if dict_features[domain][feat]["use"] == "no":
                    continue
                # Check if tag is defined
                try:
                    js_tag = dict_features[domain][feat]["tag"]
                    if isinstance(js_tag, list):
                        if any(tag in js_t for js_t in js_tag):
                            features_tag[domain].update(
                                {feat: dict_features[domain][feat]},
                            )
                    elif js_tag == tag:
                        features_tag[domain].update({feat: dict_features[domain][feat]})
                except KeyError:
                    continue
        # To remove empty dicts
        return {d: features_tag[d] for d in list(features_tag.keys()) if bool(features_tag[d])}


def feature_catalog(domain="all"):
    """Describe the features of TSFEL and how they react to changes of the signal.

    Use it to choose features. For example, features that do not depend on the offset suit sensors
    that drift, and features without a unit can be compared between sensors with other units.

    Parameters
    ----------
    domain : str, list of str, or None, default="all"
        The domains to include, as in :func:`get_features_by_domain`.

    Returns
    -------
    pd.DataFrame
        One row per feature, indexed by its name, with the columns:

        - ``domain``, ``function`` and ``description``.
        - ``parameters``: The default parameters.
        - ``default``: Whether ``get_features_by_domain()`` includes the feature.
        - ``n_values``: The number of values that the feature returns with the default parameters, for long enough windows.
        - ``unit``: The unit of the values, where ``signal`` is the unit of the signal and the sampling frequency
          is in Hz. It is ``"1"`` for features without a unit, and missing for features that do not follow a power
          of the signal or of the sampling frequency. Time counted in samples has no unit.
        - ``scale_invariant``: Whether the feature stays the same when the signal is multiplied by a positive number.
        - ``offset_invariant``: Whether the feature stays the same when a constant is added to the signal.
        - ``min_samples``: The shortest window for which the feature can be computed with the default parameters.
    """
    config = get_features_by_domain(domain)
    defaults = get_features_by_domain()
    properties = load_json(tsfel.__path__[0] + "/feature_extraction/feature_properties.json")
    rows = {}
    for name_domain, features in config.items():
        for feature, settings in features.items():
            function = settings["function"].removeprefix("tsfel.")
            known = properties[function]
            rows[feature] = {
                "domain": name_domain,
                "function": function,
                "description": settings["description"],
                "parameters": settings["parameters"] or {},
                "default": defaults[name_domain][feature]["use"] == "yes",
                "n_values": known["n_values"],
                "unit": _unit(known["signal_exponent"], known["fs_exponent"]),
                "scale_invariant": known["signal_exponent"] == 0,
                "offset_invariant": known["offset_invariant"],
                "min_samples": known["min_samples"],
            }
    return pd.DataFrame.from_dict(rows, orient="index")


def _unit(signal_exponent, fs_exponent):
    """Write the unit of a feature that is proportional to powers of the signal and of the sampling frequency."""
    if signal_exponent is None or fs_exponent is None:
        return None
    parts = []
    if signal_exponent:
        parts.append("signal" if signal_exponent == 1 else f"signal^{signal_exponent}")
    if fs_exponent:
        parts.append({1: "Hz", -1: "s"}[fs_exponent])
    return " * ".join(parts) or "1"


def get_number_features(dict_features):
    """Count the total number of features based on input parameters of each
    feature.

    Parameters
    ----------
    dict_features : dict
        Dictionary with features settings

    Returns
    -------
    int
        Feature vector size
    """
    number_features = 0
    for domain in dict_features:
        for feat in dict_features[domain]:
            if dict_features[domain][feat]["use"] == "no":
                continue
            n_feat = dict_features[domain][feat]["n_features"]

            if isinstance(n_feat, int):
                number_features += n_feat
            else:
                n_feat_param = dict_features[domain][feat]["parameters"][n_feat]
                if isinstance(n_feat_param, int):
                    number_features += n_feat_param
                else:
                    n_feat_param_list = safe_eval_string(n_feat_param)
                    number_features += len(n_feat_param_list)

    return number_features
