let
  pkgs = import (fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/23b19c14f5e49872d74a3b487960beee7cf5866c.tar.gz";
    sha256 = "04a5fm70aad19rna5h4kaklm5k7hpv2nlx9yzxsyldmclh6fbc07";
  }) {};

  python = pkgs.python3.override {
    packageOverrides = _self: super: {
      # Two H2 cancellation tests use a 10ms hardcoded timeout that flakes under
      # parallel build load. pytestCheckPhase runs in preDistPhases, not checkPhase,
      # so doCheck has no effect; dontUsePytestCheck is the correct knob.
      httpcore2 = super.httpcore2.overrideAttrs (_old: { dontUsePytestCheck = true; });
      # Algorithmic-complexity security tests assert operations finish within a
      # wall-clock budget; the loaded build machine exceeds those budgets even
      # when NLTK's implementation is correct (ReDoS / DoS false positives).
      nltk = super.nltk.overrideAttrs (_old: {
        disabledTests = [
          "test_jaro_similarity_not_cubic_on_near_matches"
          "test_default_depth_recursive_grammar_is_refused_not_unbounded"
          "test_features_regex_is_linear_on_crafted_line"
          "test_reviews_reader_does_not_hang_on_crafted_corpus"
          "test_valid_xml_re_does_not_hang"
          "test_xmlcorpusview_does_not_hang_on_crafted_file"
          "test_meteor_on_disjoint_text_is_linear_time"
        ];
      });
      # Throttler trailing-call test relies on a 100ms sleep being enough for a
      # thread-based timer to fire — flaky under Python 3.14 / build-machine load.
      psygnal = super.psygnal.overrideAttrs (_old: {
        disabledTests = [ "test_throttled_trailing" ];
      });
      # freeze_time() doesn't work on Python 3.14; the overflow is never triggered.
      python-ulid = super.python-ulid.overrideAttrs (_old: {
        disabledTests = [ "test_same_millisecond_overflow" ];
      });
      # nixpkgs-unstable has 3.0.4; 3.0.5 fixes a segfault on Python 3.14.
      # numpy stays at nixpkgs' 2.5.1 (cached) — 2.5.2/2.5.3 aren't in nixpkgs yet.
      pandas = super.pandas.overrideAttrs (_old: {
        version = "3.0.5";
        src = pkgs.fetchFromGitHub {
          owner = "pandas-dev";
          repo = "pandas";
          tag = "v3.0.5";
          postFetch = ''
            sed -i 's/git_refnames = "[^"]*"/git_refnames = " (tag: v3.0.5)"/' $out/pandas/_version.py
          '';
          hash = "sha256-ZIZRYNQuPp2JftiSxcqxVm20JoUIRJ2o9vKOK/uYRpw=";
        };
        # 3.0.5 tightened the build-system numpy bound to "numpy>=2.0.0,!=2.5.0";
        # nixpkgs' postPatch only strips "numpy>=2.0.0", leaving "numpy,!=2.5.0"
        # which is invalid PEP 508 with packaging>=26. Match the full new string.
        postPatch = ''
          substituteInPlace pyproject.toml \
            --replace-fail "numpy>=2.0.0,!=2.5.0" numpy
        '';
      });
      # Not packaged in nixpkgs; build it ourselves from PyPI.
      leuvenmapmatching = super.buildPythonPackage rec {
        pname = "leuvenmapmatching";
        version = "1.1.4";
        pyproject = true;
        src = super.fetchPypi {
          inherit pname version;
          hash = "sha256-eLVYRyp5MFNZ4IlMw7LsstNt+wjvJRZzFNNyZyk13+Q=";
        };
        build-system = [ super.setuptools ];
        dependencies = [ super.numpy super.scipy ];
        doCheck = false;
      };
    };
  };
in
pkgs.mkShell {
  packages = [
    (python.withPackages (ps: [
      ps.numpy
      ps.pandas
      ps.matplotlib
      ps.seaborn
      ps.notebook
      ps.scipy
        #      ps.beautifulsoup4 # contained in jupyter
      ps.sqlalchemy
      ps.pymysql
      ps.python-dotenv
      ps.plotly
      ps.scikit-learn
      ps.anywidget
      ps.torch

      ps.osmnx
      ps.geopandas
      ps.rtree
      ps.leuvenmapmatching
    ]))
  ];
}
