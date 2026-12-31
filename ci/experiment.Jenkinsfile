pipeline {
    agent { label 'hybridrag-python' }
    options {
        skipDefaultCheckout(true)
        disableConcurrentBuilds()
        timeout(time: 90, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }
    parameters {
        choice(name: 'EXPERIMENT', choices: ['preflight', 'E1'], description: 'E1 uses 1000 training questions and seed 42.')
        string(name: 'VALIDATION_BUILD', defaultValue: '', description: 'Successful HybridRAG-Validation build for this exact revision')
    }
    stages {
        stage('Check revision') {
            steps {
                deleteDir()
                checkout scm
                script {
                    if (!(params.VALIDATION_BUILD ==~ /[1-9][0-9]*/)) {
                        error('Enter a numeric validation build number')
                    }
                }
                copyArtifacts projectName: 'HybridRAG-Validation',
                    selector: specific(params.VALIDATION_BUILD),
                    filter: 'dist/*.tar.gz,dist/*.sha256', target: 'validated'
                sh '''
                    set -eu
                    command -v ssh
                    bash ci/package.sh
                    name=hybridrag-flight-$(git rev-parse HEAD)
                    cmp "dist/$name.tar.gz" "validated/dist/$name.tar.gz"
                    cmp "dist/$name.sha256" "validated/dist/$name.sha256"
                '''
            }
        }
        stage('Run on experiment host') {
            steps {
                withCredentials([
                    sshUserPrivateKey(credentialsId: 'hybridrag-experiment-key', keyFileVariable: 'KEY'),
                    file(credentialsId: 'hybridrag-known-hosts', variable: 'HOSTS')
                ]) {
                    sh 'bash ci/deliver.sh'
                }
                archiveArtifacts artifacts: 'results/*.json,results/*.sha256', fingerprint: true
            }
        }
    }
    post { cleanup { deleteDir() } }
}
