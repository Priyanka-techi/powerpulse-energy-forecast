def callback(commit):
    if commit.author_name == b'lookmohan':
        commit.author_name = b'Priyanka-techi'
        commit.author_email = b'abipriyanka424@gmail.com'

    if commit.committer_name == b'lookmohan':
        commit.committer_name = b'Priyanka-techi'
        commit.committer_email = b'abipriyanka424@gmail.com'