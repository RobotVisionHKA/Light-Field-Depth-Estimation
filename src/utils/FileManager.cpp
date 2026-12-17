// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#include "FileManager.h"


/**
 * @brief Check if a directory exists.
 * @param sPath The directory path as a std::string.
 * @return True if the path exists and is a directory, false otherwise.
 */
bool fileManagement::dirExists(const std::string& sPath) {
    if (!fs::exists(sPath) || !fs::is_directory(sPath)) {
        std::cerr << "The given path is not a valid directory: " << sPath << std::endl;
        return false;
    }
    return true;
}

/**
 * @brief Check if the parent directory of a file or directory exists.
 * @param sPath The path to a file or directory as a std::string.
 * @return True if the parent directory exists, false otherwise.
 */
bool fileManagement::parentDirExists(const std::string& sPath) {
    fs::path dirPath(sPath);
    fs::path parentDir = dirPath.parent_path();

    if (!fs::exists(parentDir) || !fs::is_directory(parentDir)) {
        std::cerr << "Parent directory does not exist: " << parentDir.string() << std::endl;
        return false;
    }
    return true;
}

/**
 * @brief Check if a file exists.
 * @param sPath The file path as a std::string.
 * @return True if the file exists and is a regular file, false otherwise.
 */
bool fileManagement::fileExists(const std::string& sPath) {
    if (!fs::exists(sPath) || !fs::is_regular_file(sPath)) {
        std::cerr << "The given file does not exist: " << sPath << std::endl;
        return false;
    }
    return true;
}

/**
 * @brief List the content of the given directory.
 * @param sPath The directory's path as a std::string.
 * @param vFileList Vector of files in the directory.
 * @return True if files are present, false if the directory is empty.
 */
bool fileManagement::listDirectoryContents(const std::string& sPath, std::vector<std::string>& vFileList) {
    vFileList.clear();

    // Check if the path exists and is a directory
    if (!fs::exists(sPath) || !fs::is_directory(sPath)) {
        std::cout << "The given path is not a valid directory: " << sPath << std::endl;
        return false;
    }

    // Iterate over directory contents
    for (const auto& entry : fs::directory_iterator(sPath)) {
        if (fs::is_regular_file(entry)) {
            vFileList.push_back(entry.path().string());
        }
    }

    if (vFileList.empty()) {
        std::cout << "The directory is empty: " << sPath << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief List the content of the given directory filtered by file extension.
 * @param sPath The directory's path as a std::string.
 * @param sExtension The file extension to filter by (e.g., ".txt").
 * @param vFileList Vector of files in the directory with the specified extension.
 * @return True if files are present, false if the directory is empty or no matching files are found.
 */
bool fileManagement::listDirectoryContents(const std::string& sPath, const std::string& sExtension, std::vector<std::string>& vFileList) {
    vFileList.clear();

    // Get all files in the directory
    std::vector<std::string> allFiles;
    if (!listDirectoryContents(sPath, allFiles)) {
        return false;
    }

    // Filter by extension
    for (const auto& file : allFiles) {
        if (fs::path(file).extension() == sExtension) {
            vFileList.push_back(file);
        }
    }

    if (vFileList.empty()) {
        std::cout << "No files with the extension " << sExtension << " found in directory: " << sPath << std::endl;
        return false;
    }

    return true;
}


/**
 * @brief Copy Files from a given directory to another.
 * @param sPathSource The source directory's path as a std::string.
 * @param sExtension The directory's path as a std::string.
 * @return True if files are present, false if the directory is empty or no matching files are found.
 */
bool fileManagement::cpFile(const std::string& sPathSource, const std::string& sPathDestination) {
    // Call the overloaded method with default option
    return cpFile(sPathSource, sPathDestination, CopyOption::KeepExistingFile);
}

/**
 * @brief Copy Files from a given directory to another.
 * @param sPathSource The source directory's path as a std::string.
 * @param sExtension The directory's path as a std::string.
 * @param CopyOption Devine how to handle conflicts.
 * @return True if files are copied, false if an error occured.
 */
bool fileManagement::cpFile(const std::string& sPathSource, const std::string& sPathDestination, const CopyOption& option) {
    fs::path pSource(sPathSource);
    fs::path pDestination(sPathDestination);

    // Validate source
    if (!dirExists(sPathSource) || !pSource.has_filename()) {
        std::cerr << "Invalid source path: " << sPathSource << std::endl;
        return false;
    }

    // Check if destination has a filename
    if (!pDestination.has_filename()) {
        std::cerr << "Invalid destination path: " << sPathDestination << std::endl;
        return false;
    }

    // Get destination parent directory and create if it doesn't exist
    std::string sDestParentPath = pDestination.parent_path().string();
    if (!dirExists(sDestParentPath) && !createDir(sDestParentPath)) {
        std::cerr << "Failed to create directory: " << sDestParentPath << std::endl;
        return false;
    }

    // Handle copy based on option
    try {
        switch (option) {
            case CopyOption::KeepExistingFile:
                if (dirExists(sPathDestination)) {
                    std::cerr << "File already exists: " << sPathDestination << std::endl;
                    return false;
                }
                fs::copy_file(pSource, pDestination, fs::copy_options::skip_existing);
                break;

            case CopyOption::OverwriteExistingFile:
                fs::copy_file(pSource, pDestination, fs::copy_options::overwrite_existing);
                break;

            default:
                std::cerr << "Invalid copy option provided." << std::endl;
                return false;
        }
    } catch (const fs::filesystem_error& e) {
        std::cerr << "Filesystem error: " << e.what() << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief Creates a directory at the specified path.
 * @param sDir The path of the directory to create.
 * @return True if the directory was successfully created, false otherwise.
 *         Returns false if the parent directory does not exist.
 */
bool fileManagement::createDir(const std::string& sDir) {
    if (!parentDirExists(sDir)) {
        std::cerr << "Parent directory does not exist: " << sDir << std::endl;
        return false;
    }

    try {
        return fs::create_directories(sDir);
    } catch (const fs::filesystem_error& e) {
        std::cerr << "Failed to create directory: " << e.what() << std::endl;
        return false;
    }
}

/**
 * @brief Creates a directory at the specified path with options for recursive creation.
 * @param sPath The path of the directory to create.
 * @param option Specifies whether to create the directory recursively or as a single directory.
 * @return True if the directory was successfully created, false otherwise.
 */
bool fileManagement::createDir(const std::string& sPath, MkDirOption option) {
    try {
        if (option == createRecursively) {
            return fs::create_directories(sPath);
        } else {
            return fs::create_directory(sPath); // Create a single directory
        }
    } catch (const fs::filesystem_error& e) {
        std::cerr << "Failed to create directory: " << e.what() << std::endl;
        return false;
    }
}

/**
 * @brief Creates a unique directory name based on the current date and time inside the given path.
 *        The directory will be named in the format "run_YYYYMMDD_HHMMSS".
 * @param sPath The base directory in which to create the new time-stamped directory.
 * @return True if the directory was successfully created, false otherwise.
 *         If the base directory does not exist, the function returns false.
 */
bool fileManagement::createCurrentDateDir(const std::string& sPath) {
    // Check if the base directory exists
    if (!dirExists(sPath)) {
        std::cerr << "Base directory does not exist: " << sPath << std::endl;
        return false;
    }

    // Get the current time
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);

    // Format the directory name with the current date and time
    std::ostringstream oss;
    oss << sPath << "/run_" << std::put_time(std::localtime(&time), "%Y%m%d_%H%M%S");
    std::string output_directory = oss.str();

    // Create the time-stamped directory
    try {
        if (fs::create_directories(output_directory)) {
            std::cout << "Created directory: " << output_directory << std::endl;
            return true;
        } else {
            std::cerr << "Failed to create directory: " << output_directory << std::endl;
            return false;
        }
    } catch (const fs::filesystem_error& e) {
        std::cerr << "Error creating directory: " << e.what() << std::endl;
        return false;
    }
}


/**
 * @brief Extracts the file extension from the given file path.
 * @param sPath The path to the file as a std::string.
 * @return The file extension as a std::string, including the leading period.
 *         If the file has no extension, an empty string is returned.
 */
std::string fileManagement::getExtension(const std::string& sPath) {
    fs::path pPath(sPath);
    return pPath.extension().string(); // Returns extension with a leading dot (e.g., ".txt")
}

/**
 * @brief Compares the file extension of a given path with the reference extension.
 * @param sPath The path to the file as a std::string.
 * @param sExtRef The reference extension to check against (can include or omit the period).
 * @return True if the file extension matches the reference extension, false otherwise.
 */
bool fileManagement::checkExtension(const std::string& sPath, const std::string& sExtRef) {
    std::string sExt = getExtension(sPath);

    // If the reference extension doesn't start with a '.', prepend it
    std::string normalizedExtRef = sExtRef;
    if (sExtRef.front() != '.') {
        normalizedExtRef = "." + sExtRef;
    }

    // Perform a case-insensitive comparison
    std::transform(sExt.begin(), sExt.end(), sExt.begin(), ::tolower);
    std::transform(normalizedExtRef.begin(), normalizedExtRef.end(), normalizedExtRef.begin(), ::tolower);

    return (sExt == normalizedExtRef);
}

/**
 * @brief Check if the given file or directory path has read, write, and execute access.
 * @param sPath The path to the file or directory as a std::string.
 * @return True if the path exists and the user has read, write, and execute permissions.
 *         False if the path does not exist or if the required permissions are missing.
 */
bool fileManagement::checkAccess(const std::string& sPath) {
    fs::path pPath(sPath);

    // Check if the path exists
    if (dirExists(sPath)) {
        std::cerr << "The specified path does not exist: " << sPath << std::endl;
        return false;
    }

    // Check for read, write, and execute permissions
    if ((fs::status(pPath).permissions() & fs::perms::owner_read) != fs::perms::none &&
        (fs::status(pPath).permissions() & fs::perms::owner_write) != fs::perms::none &&
        (fs::status(pPath).permissions() & fs::perms::owner_exec) != fs::perms::none) {
        return true;
        } else {
            std::cerr << "Access denied: Missing read, write, or execute permissions for path: " << sPath << std::endl;
            return false;
        }
}



// Legacy options
/**
* @brief Legacy options
*/
bool Exists(std::string sPath);
/**
* @brief Legacy options
*/
void DisplayFiles(std::string sPath, std::string sExtension);
/**
* @brief Legacy options
*/
bool SelectFile(std::string sPath, std::string sExtension, std::string &sOutputPath );
/**
* @brief Legacy options
*/
bool GetFileList(std::string sPath, std::string sExtension, std::vector<std::string> &vFileList);
/**
* @brief Legacy options
*/
bool CreateDir(std::string sPath );
/**
* @brief Legacy options
*/
bool FileCopy(std::string sSource, std::string sDestination, fileManagement::CopyOption option);
/**
* @brief Legacy options
*/
bool fileManagement::Exists(std::string sPath) {
    return dirExists(sPath);
}