pipeline {
    agent { label 'hybridrag-python' }
    options {
        skipDefaultCheckout(true)
        disableConcurrentBuilds()
        timeout(time: 20, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '15', artifactNumToKeepStr: '5'))
    }
    triggers { pollSCM('H/10 * * * *') }
    environment {
        OMP_NUM_THREADS = '1'
        OPENBLAS_NUM_THREADS = '1'
        MKL_NUM_THREADS = '1'
        PYTHONNOUSERSITE = '1'
        PIP_DISABLE_PIP_VERSION_CHECK = '1'
    }
    stages {
        stage('Checkout') {
            steps {
                deleteDir()
                checkout scm
                sh 'git rev-parse HEAD'
            }
        }
        stage('CPU dependencies') {
            steps {
                sh '''
                    python3.11 -m venv .venv
                    .venv/bin/python -m pip install --only-binary=:all: -c requirements.txt numpy scipy scikit-learn joblib threadpoolctl==3.5.0
                    .venv/bin/python -m pip check
                '''
            }
        }
        stage('Offline tests') {
            steps {
                sh '''
                    .venv/bin/python -m py_compile ./*.py
                    .venv/bin/python -W ignore::ResourceWarning -m unittest -v test_lab test_e1
                '''
            }
        }
        stage('Deliver source') {
            steps {
                sh 'bash ci/package.sh'
                archiveArtifacts artifacts: 'dist/*.tar.gz,dist/*.sha256', fingerprint: true
            }
        }
    }
    post { cleanup { deleteDir() } }
}
