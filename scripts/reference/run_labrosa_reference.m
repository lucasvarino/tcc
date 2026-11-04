function run_labrosa_reference(reference_dir, dataset_root, output_dir)
% Execute the original local LabROSA implementation without editing its files.
% Requires MATLAB/Octave plus the dependencies used by the original source.
% This harness does not claim equivalence to the final Ellis/Cotton 2007 system.
% Example, with absolute paths:
% addpath('/project/scripts/reference');
% run_labrosa_reference('/project/data/covers80/src', ...
%                      '/project/data/covers80/covers32k', '/project/results/reference-run');

addpath(reference_dir);
required = {'calclistftrs', 'coverTestLists', 'mp3read', 'beat', 'chrombeatftrs'};
for i = 1:length(required)
    if exist(required{i}, 'file') == 0
        error(['Missing original dependency: ', required{i}]);
    end
end
if exist(output_dir, 'dir') ~= 0
    error('Output directory already exists; use a new directory.');
end
lists = cell(1, 2);
for i = 1:2
    first = fullfile(dataset_root, ['list', num2str(i), '.list']);
    second = fullfile(dataset_root, ['list', num2str(i), '.txt']);
    if (exist(first, 'file') ~= 0) == (exist(second, 'file') ~= 0)
        error('Expected exactly one official list per side.');
    end
    if exist(first, 'file') ~= 0
        lists{i} = first;
    else
        lists{i} = second;
    end
end
mkdir(output_dir);
features_dir = fullfile(output_dir, 'features');
l1 = calclistftrs(lists{1}, dataset_root, '.mp3', features_dir, '.mat');
l2 = calclistftrs(lists{2}, dataset_root, '.mp3', features_dir, '.mat');
[R, S, T, C] = coverTestLists(l1, l2, 0.5, 2, 1);
if exist('OCTAVE_VERSION', 'builtin')
    save('-mat7-binary', fullfile(output_dir, 'reference_scores.mat'), 'R', 'S', 'T', 'C', 'l1', 'l2');
else
    save(fullfile(output_dir, 'reference_scores.mat'), 'R', 'S', 'T', 'C', 'l1', 'l2', '-v7');
end
end
